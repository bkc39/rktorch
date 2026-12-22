#lang racket/base

(module+ test
  (require (only-in racket/list group-by last)
           (only-in racket/match match match-define match-lambda)
           rackunit
           (only-in "../nn.rkt" Linear mse-loss parameters sgd step-lr)
           "../train.rkt"
           (only-in "private/blame.rkt" blames-caller?)
           (only-in "private/monitor-world.rkt"
                    fit-keywords fixture monitor-row rated-trainer single)
           (only-in "private/plain-sgd.rkt" plain-sgd)
           (only-in "private/trainer-kit.rkt"
                    apply-keywords collecting-logger collecting-steps toy-loader)
           (only-in "private/within.rkt" bounded-test))

  (define blames-this-test? (blames-caller? "hparam-monitor-test"))

  (test-case "T4b-L1: a bad argument blames the caller"
    (for ([make (in-list (list (lambda () (hparam-monitor #:logging-interval 'batch))
                               (lambda () (hparam-monitor #:log-momentum? 1))
                               (lambda () (hparam-monitor #:log-weight-decay? 1))
                               (lambda () (hparam-monitor #:hparams 'temperature))))])
      (check-exn blames-this-test? make))
    (check-true (hparam-monitor? (hparam-monitor)))
    (check-false (hparam-monitor? 5)))

  (define-trainer Annealed (net temperature scale)
    (define-init () (set! net (Linear 2 1)) (set! temperature 1.0) (set! scale 3))
    (define-hparams temperature scale)
    (define-optimizers (sgd (parameters net) #:lr 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (test-case "T4b-L1: an unknown hyperparameter raises, naming it and the trainer's"
    (check-exn (lambda (e)
                 (for/and ([rx (in-list '(#rx"^hparam-monitor: " #rx"temprature" #rx"temperature"
                                                                 #rx"scale"))])
                   (regexp-match? rx (exn-message e))))
               (lambda ()
                 (fit (Annealed) (toy-loader 2) #:max-epochs 1 #:logger #f
                      #:callbacks (list (hparam-monitor #:hparams '(scale temprature)))))))

  (define (logged-rows trainer batches monitor keywords #:callbacks [callbacks '()])
    (define l (collecting-logger))
    (apply-keywords fit
                    (list* (cons '#:logger l)
                           (cons '#:callbacks (append callbacks (list monitor)))
                           keywords)
                    trainer
                    (toy-loader (* 2 batches)))
    (for/list ([row (in-list (collecting-steps l))])
      (match-define (cons step metrics) row)
      (list (if (hash-has-key? metrics 'epoch) 'step 'epoch)
            step
            (hash-remove metrics 'epoch))))

  (define (last-of-each-step rows)
    (map last (group-by (match-lambda [(list hook step _) (cons hook step)]) rows)))

  (define (expected-rows case)
    (for/list ([row (in-list (last-of-each-step (hash-ref case 'rows)))])
      (match-define (list hook step metrics) row)
      (list hook
            step
            (for/hasheq ([(k v) (in-hash metrics)])
              (values k (single v))))))

  (bounded-test "T4b-L2: the rows are LearningRateMonitor's"
    (for ([(name case) (in-hash (hash-ref fixture 'learning-rate))])
      (define monitor
        (hparam-monitor #:logging-interval (hash-ref case 'interval)
                        #:log-momentum? (hash-ref case 'momentum?)
                        #:log-weight-decay? (hash-ref case 'weight-decay?)))
      (check-equal? (logged-rows (rated-trainer case)
                                 (hash-ref (hash-ref case 'fit) 'batches)
                                 monitor
                                 (fit-keywords case))
                    (expected-rows case)
                    (format "~a" name))))

  (define (schedule t) (/ 1.0 (add1 t)))

  (define (annealed-rows monitor #:accumulate [accumulate 1])
    (for/list ([row (in-list (logged-rows (Annealed)
                                          4
                                          monitor
                                          (list (cons '#:max-epochs 2)
                                                (cons '#:accumulate-grad-batches accumulate)
                                                (cons '#:log-every-n-steps 1))
                                          #:callbacks
                                          (list (hparam-scheduler 'temperature schedule))))])
      (match-define (list hook step metrics) row)
      (list hook step (monitor-row metrics "hparam/"))))

  (bounded-test "T4b-L3: 'all logs trainer-hparams, a scheduled one at its schedule's value"
    (for ([accumulate (in-list '(1 2))])
      (check-equal? (annealed-rows (hparam-monitor #:logging-interval 'step)
                                   #:accumulate accumulate)
                    (for/list ([step (in-range (/ 8 accumulate))])
                      (list 'step
                            step
                            (hasheq 'hparam/temperature (single (schedule step))
                                    'hparam/scale 3.0))))))

  (bounded-test "T4b-L3: a list of hyperparameters logs those alone, and an empty one none"
    (define (keys-of names)
      (match-define (cons (list _ _ metrics) _) (annealed-rows (hparam-monitor #:hparams names)))
      (hash-keys metrics))
    (check-equal? (keys-of '(scale)) '(hparam/scale))
    (check-equal? (keys-of '()) '()))

  (define-trainer Decayed (net interval)
    (define-init (i) (set! net (Linear 2 1)) (set! interval i))
    (define-optimizers
      (define opt (sgd (parameters net) #:lr 0.1))
      (if interval
          (values opt (scheduler-config (step-lr opt #:step-size 1 #:gamma 0.5)
                                        #:interval interval))
          opt))
    (define-training-step (x y) (mse-loss (net x) y)))

  (bounded-test "T4b-L19: run-metric reads each epoch's row at its start and the last at its end"
    (define batches 3)
    (define epochs 3)
    (for* ([logging (in-list '(#f step epoch))] [scheduled (in-list '(#f step epoch))])
      (define what (format "logging ~a, scheduler ~a" logging scheduled))
      (define l (collecting-logger))
      (define starts '())
      (define ends '())
      (define reader
        (lambda-callback #:on-train-batch-start
                         (lambda (r . _)
                           (when (= 0 (run-batch-index r))
                             (set! starts (cons (run-metric r 'lr-SGD) starts))))
                         #:on-train-epoch-end
                         (lambda (r) (set! ends (cons (run-metric r 'lr-SGD) ends)))))
      (void (fit (Decayed scheduled) (toy-loader (* 2 batches)) #:max-epochs epochs
                 #:log-every-n-steps 1 #:logger l
                 #:callbacks (list (hparam-monitor #:logging-interval logging) reader)))
      (define rates-by-epoch
        (for/list ([epoch (in-range epochs)])
          (for/list ([row (in-list (collecting-steps l))]
                     #:when (= epoch (quotient (car row) batches))
                     #:when (hash-has-key? (cdr row) 'lr-SGD))
            (hash-ref (cdr row) 'lr-SGD))))
      (check-equal? (reverse starts) (map car rates-by-epoch) what)
      (check-equal? (reverse ends) (map last rates-by-epoch) what)))

  (bounded-test "without a logger the values still reach run-metrics"
    (define r
      (fit (Annealed) (toy-loader 4) #:max-epochs 1 #:logger #f
           #:callbacks (list (hparam-monitor #:logging-interval 'epoch))))
    (check-equal? (run-metric r 'lr-SGD) (single 0.1))
    (check-equal? (run-metric r 'hparam/scale) 3.0))

  (define-trainer Handmade (net)
    (define-init () (set! net (Linear 2 1)))
    (define-optimizers (plain-sgd (parameters net) 0.1))
    (define-training-step (x y) (mse-loss (net x) y)))

  (bounded-test "an optimizer without hyperparameters logs no rate"
    (check-equal? (logged-rows (Handmade) 2 (hparam-monitor) '((#:max-epochs . 1))) '())))
