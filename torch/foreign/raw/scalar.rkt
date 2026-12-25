#lang racket/base

(provide scalar-integer
         scalar-kind
         scalar-real)

(define absent 0)
(define real 1)
(define integer 2)

(define smallest (- (expt 2 63)))
(define largest (sub1 (expt 2 63)))

(define (scalar-kind who v #:optional? [optional? #f])
  (cond
    [(exact-integer? v)
     (unless (<= smallest v largest)
       (raise-argument-error who "(integer-in (- (expt 2 63)) (sub1 (expt 2 63)))" v))
     integer]
    [(real? v) real]
    [(and optional? (not v)) absent]
    [else
     (raise-argument-error who
                           (if optional?
                               "(or/c #f flonum? (and/c rational? exact?))"
                               "(or/c flonum? (and/c rational? exact?))")
                           v)]))

(define (scalar-real v)
  (if (and (real? v) (not (exact-integer? v))) (real->double-flonum v) 0.0))

(define (scalar-integer v)
  (if (exact-integer? v) v 0))
