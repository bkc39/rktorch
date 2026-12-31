#lang racket/base

(require (for-syntax racket/base))

(provide define-field
         define-field*
         define-forward
         define-on-move)

(begin-for-syntax
  (define ((outside definers) stx)
    (raise-syntax-error #f (format "only allowed directly inside ~a" definers) stx)))

(define-syntax define-field (outside "define-layer, define-trainer or define-callback"))
(define-syntax define-field* (outside "define-layer, define-trainer or define-callback"))
(define-syntax define-forward (outside "define-layer or define-trainer"))
(define-syntax define-on-move (outside "define-layer"))
