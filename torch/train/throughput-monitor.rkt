#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c unconstrained-domain->)
         (only-in "trainer.rkt" callback? define-callback define-init))

(define-callback throughput-monitor (batch-size-fn length-fn window-size)
  #:contract
  (->* ()
       (#:batch-size-fn (or/c #f (unconstrained-domain-> exact-nonnegative-integer?))
        #:length-fn (or/c #f (unconstrained-domain-> exact-nonnegative-integer?))
        #:window-size (and/c exact-integer? (>=/c 2)))
       callback?)
  #:kind plain
  (define-init (#:batch-size-fn [size-of #f] #:length-fn [length-of #f]
                #:window-size [window 100])
    (set! batch-size-fn size-of)
    (set! length-fn length-of)
    (set! window-size window)))
