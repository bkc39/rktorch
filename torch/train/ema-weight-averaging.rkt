#lang racket/base

(require (only-in racket/contract/base -> ->* or/c real-in)
         (only-in "private/averaging.rkt"
                  averaging-count averaging-latest-step finish-on-average! fresh-averaging
                  load-average! move-average! rule set-averaging-latest-step! settle-average!
                  swap-average-in! swap-average-out! training-weights update-average!)
         (only-in "private/state.rkt" run-averaging set-run-averaging!)
         (only-in "trainer.rkt"
                  define-callback define-field define-hook define-reader define-state-key run))

(define-callback (ema-weight-averaging #:decay [decay 0.999]
                                       #:use-buffers? [use-buffers? #t]
                                       #:update-every-n-steps [every 1]
                                       #:update-starting-at-step [start #f])
  #:contract
  (->* ()
       (#:decay (or/c (real-in 0 1) (-> exact-nonnegative-integer? (real-in 0 1)))
        #:use-buffers? boolean?
        #:update-every-n-steps exact-positive-integer?
        #:update-starting-at-step (or/c #f exact-nonnegative-integer?))
       ema-weight-averaging?)
  #:kind plain
  (define config (rule decay use-buffers? every start))
  (define-field average (fresh-averaging config))
  (define-state-key "EMAWeightAveraging")
  (define-hook (setup stage)
    (when (eq? stage 'fit)
      (set! average (fresh-averaging config))
      (set-run-averaging! run average)))
  (define-hook (on-fit-start) (move-average! run))
  (define-hook (on-train-batch-end _loss _extra . _batch)
    (update-average! run)
    (set! average (run-averaging run)))
  (define-hook (on-validation-start) (swap-average-in! run))
  (define-hook (on-validation-end) (swap-average-out! run))
  (define-hook (on-train-end) (finish-on-average! run))
  (define-hook (on-fit-end)
    (finish-on-average! run)
    (set! average (run-averaging run)))
  (define-hook (on-exception _exn)
    (set! average (or (run-averaging run) average))
    (settle-average! run))
  (define-hook (on-save-checkpoint tree)
    (define saved (run-averaging run))
    (when saved
      (hash-set! tree "current_model_state" (training-weights run))
      (hash-set! tree "averaging_state" (hash "n_averaged" (averaging-count saved)))))
  (define-hook (on-load-checkpoint tree)
    (when (run-averaging run)
      (load-average! run tree)))
  (define-hook (state-dict)
    (hash "latest_update_step" (averaging-latest-step (or (run-averaging run) average))))
  (define-hook (load-state! state)
    (set-averaging-latest-step! (run-averaging run) (hash-ref state "latest_update_step")))
  (define-reader (n-averaged) #:contract exact-nonnegative-integer? (averaging-count average)))
