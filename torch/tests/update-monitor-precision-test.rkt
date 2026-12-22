#lang racket/base

(module+ test
  (require (only-in racket/match match match-define)
           (only-in racket/math infinite?)
           rackunit
           (only-in "../data/loader.rkt" dataloader tensor-dataset)
           (only-in "../foreign.rkt" with-default-device)
           (only-in "../main.rkt"
                    * + - cuda-available? cuda-device item manual-seed! mean ones randn)
           (only-in "../nn.rkt" Parameter adamw grad-scaler grad-scaler-scale-loss
                    grad-scaler-step! grad-scaler-unscale! grad-scaler-update! parameters sgd)
           (only-in (submod "../nn/grad-scaler.rkt" private) grad-scaler-pending-factor)
           (only-in "../train.rkt"
                    define-callback define-hook define-init define-optimizers define-trainer
                    define-training-step fit lambda-callback run run-batch-index update-monitor)
           (only-in "../train/private/state.rkt" set-run-grad-scaler!)
           (only-in "private/monitor-world.rkt" monitor-row)
           (only-in "private/trainer-kit.rkt" collecting-logger collecting-metrics)
           (only-in "private/within.rkt" bounded-test))

  (define-trainer Elementwise (scale shift make loss-of)
    (define-init (optimizer [change (lambda (_r loss) loss)])
      (set! scale (Parameter (randn 4)))
      (set! shift (Parameter (randn 4)))
      (set! make optimizer)
      (set! loss-of change))
    (define-optimizers (make (list scale shift)))
    (define-training-step (x y)
      (define off (- (+ (* x scale) shift) y))
      (loss-of run (mean (* off off)))))

  (define ((plain fused?) params) (sgd params #:lr 0.1 #:fused? fused?))

  (define (norm-rows trainer #:precision [precision '32-true] #:device [device #f]
                     #:callbacks [callbacks '()] #:rows [rows 2])
    (define l (collecting-logger))
    (define batches (dataloader (tensor-dataset (randn 12 4) (randn 12 4)) #:batch-size rows))
    (void (fit trainer batches #:max-epochs 1 #:logger l #:log-every-n-steps 1
               #:accumulate-grad-batches 2 #:precision precision #:device device
               #:callbacks (append callbacks (list (update-monitor)))))
    (for/list ([metrics (in-list (collecting-metrics l))])
      (for*/hasheq ([prefix (in-list '("param-norm/" "grad-norm/" "update-ratio/"))]
                    [(k v) (in-hash (monitor-row metrics prefix))])
        (values k v))))

  (define (check-rows-near actual expected tolerance what)
    (check-equal? (length actual) (length expected) what)
    (for ([row (in-list actual)] [reference (in-list expected)])
      (check-equal? (hash-count row) 6 what)
      (for ([(key v) (in-hash reference)])
        (check-= (hash-ref row key) v (* tolerance (abs v)) (format "~a, ~a" what key)))))

  (define (no-loss-at-a-window-end r loss)
    (and (even? (run-batch-index r)) loss))

  (define losses
    (list (cons "every loss" (lambda (_r loss) loss))
          (cons "a last loss of #f" no-loss-at-a-window-end)))

  (define (scaling)
    (lambda-callback #:on-fit-start
                     (lambda (r)
                       (set-run-grad-scaler! r (grad-scaler #:device 'cpu #:init-scale 1024.0)))))

  (bounded-test "the loss scale is divided out, fused and not, on the CPU"
    (for* ([fused? (in-list '(#f #t))] [entry (in-list losses)])
      (match-define (cons what change) entry)
      (define (rows callbacks)
        (manual-seed! 7)
        (norm-rows (Elementwise (plain fused?) change) #:callbacks callbacks))
      (define expected (rows '()))
      (define actual (rows (list (scaling))))
      (match-define (list first-expected _ ...) expected)
      (match-define (list first-actual _ ...) actual)
      (check-rows-near (list first-actual) (list first-expected) 1e-5
                       (format "~a, fused ~a" what fused?))
      (unless (equal? what "a last loss of #f")
        (check-rows-near actual expected 1e-5 (format "~a, fused ~a" what fused?)))))

  (define (overflow-at-a-window-end r loss)
    (if (odd? (run-batch-index r)) (* loss +inf.0) loss))

  (bounded-test "an overflowed window logs +inf.0"
    (for ([fused? (in-list '(#f #t))])
      (manual-seed! 8)
      (match-define (list row _ ...)
        (norm-rows (Elementwise (plain fused?) overflow-at-a-window-end)
                   #:callbacks (list (scaling)) #:rows 1))
      (check-true (infinite? (hash-ref row 'grad-norm/scale)))))

  (test-case "a scaler's factor is pending from the first scaled loss until the unscale"
    (define weight (Parameter (ones 2)))
    (define opt (sgd (list weight) #:lr 0.1))
    (define s (grad-scaler #:device 'cpu #:init-scale 8.0))
    (check-false (grad-scaler-pending-factor s opt))
    (void (grad-scaler-scale-loss s (mean weight)))
    (check-equal? (item (grad-scaler-pending-factor s opt)) 8.0)
    (grad-scaler-unscale! s opt)
    (check-false (grad-scaler-pending-factor s opt))
    (grad-scaler-step! s opt)
    (check-false (grad-scaler-pending-factor s opt)))

  (bounded-test "T4b-L16: CUDA '16-mixed norms are those of '32-true, fused and not"
    (cond
      [(not (cuda-available?))
       (displayln "[update-monitor-precision-test] T4b-L16 skipped: no CUDA")]
      [else
       (for* ([fused? (in-list '(#f #t))] [entry (in-list losses)])
         (match-define (cons what change) entry)
         (define (first-row precision)
           (with-default-device (cuda-device)
             (manual-seed! 9)
             (match-define (list row _ ...)
               (norm-rows (Elementwise (plain fused?) change)
                          #:precision precision #:device (cuda-device)))
             (list row)))
         (check-rows-near (first-row '16-mixed) (first-row '32-true) 1e-4
                          (format "~a, fused ~a" what fused?)))])))
