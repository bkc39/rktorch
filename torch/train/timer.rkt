#lang racket/base

(require (only-in racket/contract/base ->* >=/c and/c or/c)
         (only-in "private/types.rkt" define-named-contract)
         (only-in "run.rkt" interval/c)
         (only-in "trainer.rkt" define-callback define-init define-reader))

(define-named-contract timer-duration/c
  (or/c #f (and/c rational? (>=/c 0)) #px"^\\d+:\\d\\d:\\d\\d:\\d\\d$"))

(define (unimplemented)
  (error 'timer "not implemented"))

(define-callback timer (settings)
  #:contract
  (->* () (#:duration timer-duration/c #:interval interval/c #:verbose? boolean?) timer?)
  #:kind plain
  (define-init (#:duration [duration #f] #:interval [interval 'step] #:verbose? [verbose? #t])
    (set! settings (list duration interval verbose?)))
  (define-reader (time-elapsed) #:contract (and/c real? (>=/c 0)) (unimplemented))
  (define-reader (time-remaining) #:contract (or/c #f real?) (unimplemented)))
