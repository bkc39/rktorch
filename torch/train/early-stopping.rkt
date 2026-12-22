#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "trainer.rkt" define-callback define-init define-reader))

(define-named-contract stop-reason/c
  (or/c #f 'stopping-threshold 'divergence-threshold 'patience-exhausted 'non-finite))

(define (unimplemented)
  (error 'early-stopping "not implemented"))

(define-callback early-stopping (criteria)
  #:contract
  (->* (symbol?)
       (#:min-delta (and/c rational? (>=/c 0))
        #:patience exact-nonnegative-integer?
        #:verbose? boolean?
        #:mode (or/c 'min 'max)
        #:strict? boolean?
        #:check-finite? boolean?
        #:stopping-threshold (or/c #f rational?)
        #:divergence-threshold (or/c #f rational?)
        #:check-on-train-epoch-end (or/c 'auto boolean?))
       early-stopping?)
  #:kind monitor
  (define-init (monitor
                #:min-delta [min-delta 0.0]
                #:patience [patience 3]
                #:verbose? [verbose? #f]
                #:mode [mode 'min]
                #:strict? [strict? #t]
                #:check-finite? [check-finite? #t]
                #:stopping-threshold [stopping #f]
                #:divergence-threshold [divergence #f]
                #:check-on-train-epoch-end [on-epoch-end 'auto])
    (set! criteria (list monitor min-delta patience verbose? mode strict? check-finite? stopping
                         divergence on-epoch-end)))
  (define-reader (best-score) #:contract (or/c #f flonum?) (unimplemented))
  (define-reader (wait-count) #:contract exact-nonnegative-integer? (unimplemented))
  (define-reader (stopped-epoch) #:contract (or/c #f exact-nonnegative-integer?) (unimplemented))
  (define-reader (reason) #:contract stop-reason/c (unimplemented))
  (define-reader (message) #:contract (or/c #f string?) (unimplemented)))
