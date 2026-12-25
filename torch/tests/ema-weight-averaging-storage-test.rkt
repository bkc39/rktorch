#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in threading ~>)
           (only-in "../main.rkt" * + @ arange copy! mean narrow reshape tensor->list transpose zeros)
           (only-in "../nn.rkt" Buffer Linear Parameter mse-loss parameters sgd)
           (only-in "../private/util.rkt" with-temporary-directory)
           "../train.rkt"
           (only-in "private/averaging-world.rkt"
                    batches-per-epoch fitted noting-weights raising-at saving seeded train val
                    weights-of)
           (only-in "private/comparable.rkt" comparable)
           (only-in "private/exception-kit.rkt" breaking-at)
           (only-in "private/race-harness.rkt" with-race-hook)
           (only-in "private/trainer-kit.rkt" apply-keywords))

  (define (counted n) (+ 1.0 (arange n)))

  (define (prediction whole bias x)
    (~> x (@ whole) (@ (reshape (counted 4) 4 1)) (+ bias)))

  (define-trainer Sharing (whole part bias)
    (define-init (share)
      (define base (* 0.01 (reshape (counted 16) 4 4)))
      (set! whole (Parameter base))
      (set! part (share base))
      (set! bias (Parameter (zeros 1))))
    (define-optimizers (sgd (list whole bias) #:lr 0.003))
    (define-training-step (x y) (mse-loss (prediction whole bias x) y))
    (define-validation-step (x y)
      (log! 'val-loss (+ (mse-loss (prediction whole bias x) y) (mean (* part part))))))

  (define (columns t) (narrow t 1 0 3))
  (define (transposed-parameter t) (Parameter (transpose t 0 1)))
  (define (narrow-parameter t) (Parameter (columns t)))
  (define (transposed-buffer t) (Buffer (transpose t 0 1)))
  (define (narrow-buffer t) (Buffer (columns t)))

  (define (check-sharing law check)
    (for* ([share (in-list (list transposed-parameter narrow-parameter
                                 transposed-buffer narrow-buffer))]
           [use-buffers? (in-list '(#t #f))])
      (test-case (format "~a: ~a over one storage, #:use-buffers? ~a"
                         law (object-name share) use-buffers?)
        (check (lambda () (Sharing share))
               (lambda () (ema-weight-averaging #:decay 0.9 #:use-buffers? use-buffers?))))))

  (check-sharing
   "E5: the best file is the model that was scored"
   (lambda (make averaging)
     (for ([weights-only? (in-list '(#f #t))])
       (with-temporary-directory (dir #:template "averaged-~a")
         (define saver
           (model-checkpoint #:dirpath dir #:monitor 'val-loss #:save-weights-only? weights-only?))
         (void (fitted (make) (list (averaging) saver)))
         (define best (model-checkpoint-best-model-path saver))
         (check-equal? (~> (make) (validate (val) #:logger #f #:ckpt-path best)
                           (run-metric 'val-loss))
                       (model-checkpoint-best-model-score saver))))))

  (define hooks
    '(#:on-train-batch-end #:on-validation-start #:on-validation-batch-end #:on-validation-end
      #:on-train-epoch-end #:on-fit-end))

  (define (check-saves make averaging path)
    (define raw #f)
    (define scored #f)
    (define saves '())
    (define (save! hook weights-only? r)
      (when (= (run-global-step r) batches-per-epoch)
        (save-checkpoint! r path #:weights-only? weights-only?)
        (set! saves (cons (list hook weights-only? (read-checkpoint path)) saves))))
    (define savers
      (for*/list ([hook (in-list hooks)] [weights-only? (in-list '(#f #t))])
        (apply-keywords lambda-callback
                        (list (cons hook (lambda (r . _) (save! hook weights-only? r)))))))
    (define look
      (lambda-callback #:on-validation-batch-end
                       (lambda (r . _) (set! scored (~> r run-trainer weights-of)))))
    (define callbacks (list (averaging) (noting-weights (lambda (w) (set! raw w))) look))
    (define plain-run (fitted (make) '() #:epochs 1))
    (define averaged-run (fitted (make) (append savers callbacks savers) #:epochs 1))
    (check-equal? raw (~> plain-run run-trainer weights-of) "training is the plain fit's")
    (check-equal? (~> averaged-run run-trainer weights-of) scored "the fit ends on the average")
    (check-not-equal? raw scored)
    (for ([saved (in-list saves)])
      (match-define (list hook weights-only? tree) saved)
      (with-check-info (['hook hook] ['weights-only? weights-only?])
        (check-equal? (~> tree (hash-ref "state_dict") comparable) scored)
        (unless weights-only?
          (check-equal? (~> tree (hash-ref "current_model_state") comparable) raw)))))

  (check-sharing
   "E3, E5: each save holds the scored and the training weights"
   (lambda (make averaging)
     (with-temporary-directory (dir #:template "averaged-~a")
       (check-saves make averaging (build-path dir "saved.ckpt")))))

  (check-sharing
   "E6: a fit continued from a finished one's file is the uninterrupted one"
   (lambda (make averaging)
     (define (weights-after path)
       (~> (fitted (make) (list (averaging)) #:ckpt-path path) run-trainer weights-of))
     (with-temporary-directory (dir #:template "averaged-~a")
       (define path (build-path dir "finished.ckpt"))
       (save-checkpoint! (fitted (make) (list (averaging)) #:epochs 2) path)
       (check-equal? (weights-after path) (weights-after #f)))))

  (define tensors-swapped 3)

  (define (check-stopped make averaging stop! arming)
    (define raw #f)
    (define tr (make))
    (with-temporary-directory (dir #:template "averaged-~a")
      (define before-swap (build-path dir "before.ckpt"))
      (define callbacks
        (list (averaging) (noting-weights (lambda (w) (set! raw w)))
              (saving '#:on-train-batch-end before-swap #:batch (sub1 batches-per-epoch)) arming
              (on-exception-checkpoint #:dirpath dir)))
      (define stopped?
        (with-race-hook stop!
          (with-handlers ([(lambda (e) (or (exn:break? e) (exn:fail? e))) (lambda (_) #t)])
            (fitted tr callbacks)
            #f)))
      (define tree (read-checkpoint (build-path dir "on_exception.ckpt")))
      (check-true stopped?)
      (check-equal? (weights-of tr) raw)
      (check-equal? (~> tree (hash-ref "current_model_state") comparable) raw)
      (check-equal? (~> tree (hash-ref "state_dict") comparable)
                    (~> before-swap read-checkpoint (hash-ref "state_dict") comparable))))

  (check-sharing
   "E4: a raise or a break at any tensor of the swap is undone"
   (lambda (make averaging)
     (for* ([point (in-list '(weight-swapped weight-kept))]
            [occurrence (in-range (* 2 tensors-swapped))])
       (with-check-info (['point point] ['occurrence occurrence])
         (define-values (raise-here! raising) (raising-at point occurrence))
         (check-stopped make averaging raise-here! raising)
         (define-values (break-here! breaking)
           (breaking-at point occurrence 1 (sub1 batches-per-epoch)))
         (check-stopped make averaging break-here! breaking)))))

  (define-trainer Holding (net empty)
    (define-init (held) (set! net (Linear 4 1)) (set! empty held))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y) (void)))

  (define-trainer Counting (net seen)
    (define-init () (set! net (Linear 4 1)) (set! seen (Buffer (zeros 1))))
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y))
    (define-validation-step (_x _y) (void (copy! seen (+ seen 1.0)))))

  (test-case "what validation writes to a buffer stays in the average, not in the training weights"
    (with-temporary-directory (dir #:template "averaged-~a")
      (define path (build-path dir "saved.ckpt"))
      (define (seen-with callbacks key)
        (define saver (saving '#:on-train-epoch-end path #:at 0))
        (void (fitted (Counting) (append callbacks (list saver)) #:epochs 1))
        (~> path read-checkpoint (hash-ref key) (hash-ref "seen") tensor->list))
      (define (averaging) (list (ema-weight-averaging)))
      (define sanity-writes '(2.0))
      (define all-writes '(4.0))
      (check-equal? (seen-with '() "state_dict") all-writes)
      (check-equal? (seen-with (averaging) "state_dict") all-writes)
      (check-equal? (seen-with (averaging) "current_model_state") sanity-writes)))

  (test-case "tensors without elements stay out of the swap"
    (define (final held val)
      (define tr (seeded (lambda () (Holding held))))
      (define averaging (ema-weight-averaging #:decay 0.5))
      (void (fit tr (train) #:val val #:max-epochs 2 #:logger #f #:callbacks (list averaging)))
      (hash-remove (weights-of tr) "empty"))
    (for ([validating (in-list (list val (lambda () #f)))])
      (define alone (final #f (validating)))
      (for ([held (in-list (list (Buffer (zeros 0 3)) (Parameter (zeros 2 0))))])
        (check-equal? (final held (validating)) alone)))))
