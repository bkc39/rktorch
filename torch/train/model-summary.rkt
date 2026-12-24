#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c)
         (only-in "trainer.rkt" callback? define-callback define-hook define-init))

(struct settings (depth out))

(define-callback model-summary (config)
  #:contract
  (->* ()
       (#:max-depth (and/c exact-integer? (>=/c -1))
        #:out (or/c #f output-port?))
       callback?)
  #:kind plain
  (define-init (#:max-depth [depth 1] #:out [out #f])
    (set! config (settings depth out)))
  (define-hook (on-fit-start)
    (error 'model-summary "not implemented: ~a" config)))
