#lang racket/base

(require (only-in racket/flonum flsingle))

(provide rounding-of)

(define (single x) (flsingle (real->double-flonum x)))

(define (rounding-of v)
  (if (= v (single v)) single real->double-flonum))
