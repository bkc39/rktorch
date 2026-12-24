#lang racket/base

(require (only-in racket/contract/base -> ->* or/c real-in)
         (only-in "trainer.rkt"
                  define-callback define-hook define-init define-reader define-state-key run))

(define (unimplemented)
  (error 'ema-weight-averaging "not implemented"))

(define-callback ema-weight-averaging (config average)
  #:contract
  (->* ()
       (#:decay (or/c (real-in 0 1) (-> exact-nonnegative-integer? (real-in 0 1)))
        #:use-buffers? boolean?
        #:update-every-n-steps exact-positive-integer?
        #:update-starting-at-step (or/c #f exact-nonnegative-integer?))
       ema-weight-averaging?)
  #:kind plain
  (define-init (#:decay [decay 0.999]
                #:use-buffers? [use-buffers? #t]
                #:update-every-n-steps [every 1]
                #:update-starting-at-step [start #f])
    (set! config (list decay use-buffers? every start))
    (set! average #f))
  (define-state-key "EMAWeightAveraging")
  (define-hook (setup _stage) (unimplemented))
  (define-hook (on-fit-start) (unimplemented))
  (define-hook (on-train-batch-end _loss _extra . _batch) (unimplemented))
  (define-hook (on-validation-start) (unimplemented))
  (define-hook (on-validation-end) (unimplemented))
  (define-hook (on-train-end) (unimplemented))
  (define-hook (on-exception _exn) (unimplemented))
  (define-hook (on-save-checkpoint _tree) (unimplemented))
  (define-hook (on-load-checkpoint _tree) (unimplemented))
  (define-hook (state-dict) (unimplemented))
  (define-hook (load-state! _state) (unimplemented))
  (define-reader (n-averaged) #:contract exact-nonnegative-integer? (unimplemented)))
