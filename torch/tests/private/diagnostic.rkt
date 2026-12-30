#lang racket/base

(require (only-in racket/dict dict-ref)
         (only-in "../../foreign.rkt" finalizer-diagnostics))

(provide diagnostic)

(define (diagnostic name)
  (dict-ref (finalizer-diagnostics) name))
