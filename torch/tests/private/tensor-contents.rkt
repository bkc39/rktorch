#lang racket/base

(require (only-in "../../main.rkt" arange dtype reshape shape tensor->list))

(provide contents
         integers)

(define (contents t)
  (list (dtype t) (shape t) (tensor->list t)))

(define (integers . dims)
  (apply reshape (arange (apply * dims) #:dtype 'int64) dims))
