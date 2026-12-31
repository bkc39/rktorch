#lang racket/base

(require (only-in rackunit check-within)
         (only-in "../../main.rkt" arange dtype reshape shape tensor->list))

(provide check-contents
         contents
         first-value
         integers)

(define (contents t)
  (list (dtype t) (shape t) (tensor->list t)))

(define (check-contents t expected)
  (check-within (contents t) expected 1e-12))

(define (first-value f)
  (make-keyword-procedure
   (lambda (kws vals . arguments)
     (define-values (best _where) (keyword-apply f kws vals arguments))
     best)))

(define (integers . dims)
  (apply reshape (arange (apply * dims) #:dtype 'int64) dims))
