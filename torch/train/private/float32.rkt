#lang racket/base

(require (only-in racket/flonum flsingle))

(provide rounding-of)

(define (rounding-of v)
  (if (= v (flsingle v)) flsingle values))
