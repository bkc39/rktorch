#lang racket/base

(require (for-syntax racket/base syntax/parse)
         (only-in ffi/unsafe _double _fun _int64)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "memory.rkt" tensor-allocator)
         (only-in "scalar.rkt" scalar-integer scalar-kind scalar-real)
         (only-in "syntax.rkt" _Tensor _Tensor/null define-torch))

(provide define-binary/raw
         define-scalar/raw
         define-unary/raw)

(define-syntax-parse-rule (define-unary/raw name:id c-id:id)
  (define-torch name
    (_fun (t : _Tensor) -> _Tensor/null)
    #:c-id c-id
    #:wrap tensor-allocator))

(define-syntax-parse-rule (define-binary/raw name:id c-id:id)
  (define-torch name
    (_fun (a : _Tensor) (b : _Tensor) -> _Tensor/null)
    #:c-id c-id
    #:wrap tensor-allocator))

(define integer-scalar (scalar-kind 'alpha 1))

(begin-for-syntax
  (define-splicing-syntax-class constant-alpha
    #:attributes ([type 1])
    (pattern (~seq #:alpha)
      #:with (type ...) #'((_double = 0.0) (_int64 = 1) (_int64 = integer-scalar)))
    (pattern (~seq)
      #:with (type ...) #'())))

;; The scalar is checked before the crossing: a raise inside it would escape
;; the allocator's uninterruptible region.
(define-syntax-parse-rule (define-scalar/raw name:id c-id:id alpha:constant-alpha)
  (begin
    (define-torch crossing
      (_fun _Tensor _double _int64 _int64 alpha.type ... -> _Tensor/null)
      #:c-id c-id
      #:wrap tensor-allocator)
    (define (name who t v)
      (crossing t (scalar-real v) (scalar-integer v)
                (scalar-kind who v #:or-tensor? #t)))))
