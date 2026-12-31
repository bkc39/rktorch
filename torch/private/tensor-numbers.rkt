#lang racket/base

(require (only-in "../foreign.rkt" dtype tensor->list to))

(provide tensor->numbers)

(define (tensor->numbers t)
  (tensor->list (if (eq? (dtype t) 'bool) (to t 'uint8) t)))
