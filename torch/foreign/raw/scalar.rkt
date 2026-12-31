#lang racket/base

(provide int64?
         int64-or-other-real?
         largest-int64
         scalar-integer
         scalar-kind
         scalar-real)

(define absent 0)
(define real 1)
(define integer 2)

(define smallest-int64 (- (expt 2 63)))
(define largest-int64 (sub1 (expt 2 63)))

(define (int64? v)
  (or (fixnum? v)
      (and (exact-integer? v) (<= smallest-int64 v largest-int64))))

(define (int64-or-other-real? v)
  (or (flonum? v)
      (int64? v)
      (and (real? v) (not (exact-integer? v)))))

(define (scalar-kind who v #:optional? [optional? #f] #:or-tensor? [or-tensor? #f])
  (cond
    [(flonum? v) real]
    [(int64? v) integer]
    [(int64-or-other-real? v) real]
    [(and optional? (not v)) absent]
    [else
     (raise-argument-error who
                           (cond
                             [optional? "(or/c #f int64-or-other-real)"]
                             [or-tensor? "(or/c tensor? int64-or-other-real)"]
                             [else "int64-or-other-real"])
                           v)]))

(define (scalar-real v)
  (cond
    [(flonum? v) v]
    [(and (real? v) (not (exact-integer? v))) (real->double-flonum v)]
    [else 0.0]))

(define (scalar-integer v)
  (if (exact-integer? v) v 0))
