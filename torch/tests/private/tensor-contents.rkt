#lang racket/base

(require (only-in racket/match match)
         (only-in rackunit check-within)
         (only-in "../../main.rkt" arange dtype reshape shape tensor->list tensor?))

(provide check-contents
         check-near
         contents
         first-value
         integers)

(define (contents t)
  (list (dtype t) (shape t) (tensor->list t)))

(define (check-contents t expected)
  (check-within (contents t) expected 1e-12))

(define (check-near t expected [tolerance 1e-6])
  (check-within (contents t)
                (match expected
                  [(? tensor?) (contents expected)]
                  [(? real?) `(float32 () (,expected))]
                  [_ expected])
                tolerance))

(define (first-value f)
  (make-keyword-procedure
   (lambda (kws vals . arguments)
     (define-values (best _where) (keyword-apply f kws vals arguments))
     best)))

(define (integers . dims)
  (apply reshape (arange (apply * dims) #:dtype 'int64) dims))
