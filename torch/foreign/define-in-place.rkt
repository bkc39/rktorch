#lang racket/base

(require (for-syntax racket/base syntax/parse/pre)
         (only-in racket/contract/base ->i)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "structs.rkt" tensor?))

(provide define/in-place)

(define-syntax-parse-rule (define/in-place (name:id receiver:id formal ...)
                            ((~literal ->i) (mandatory ...) (optional ...) condition ...)
                            body:expr ...+)
  (define/contract-out (name receiver formal ... #:return-self? [return-self? #f])
    (->i (mandatory ...)
         (optional ... #:return-self? [return-self? boolean?])
         condition ...
         [_ (return-self?) (if (supplied-or return-self?) tensor? void?)])
    body ...
    (if return-self? receiver (void))))
