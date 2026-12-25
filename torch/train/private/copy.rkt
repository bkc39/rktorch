#lang racket/base

(require (only-in "../../foreign.rkt" copy! with-no-grad zeros-like))

(provide copy-of host-copy)

(define (copied t copy)
  (with-no-grad (copy! copy t))
  copy)

(define (copy-of t)
  (copied t (zeros-like t)))

(define (host-copy t)
  (copied t (zeros-like t #:device 'cpu)))
