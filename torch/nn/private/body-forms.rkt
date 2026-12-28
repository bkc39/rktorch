#lang racket/base

(require (for-syntax racket/base))

(provide define-field
         define-field*
         define-forward
         define-on-move)

(begin-for-syntax
  (define (outside-definer stx)
    (raise-syntax-error
     #f "only allowed directly inside define-layer, define-trainer or define-callback" stx)))

(define-syntax define-field outside-definer)
(define-syntax define-field* outside-definer)
(define-syntax define-forward outside-definer)
(define-syntax define-on-move outside-definer)
