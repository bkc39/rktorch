#lang racket/base

(require (for-syntax racket/base
                     (only-in "private/trainer-syntax.rkt"
                              callback-definition trainer-definition))
         (only-in racket/contract/base -> any/c contract-out)
         (only-in "../nn/private/body-forms.rkt" define-field define-field* define-forward)
         ;; whole-module on purpose: all-from-out re-exports the import
         "private/trainer-forms.rkt"
         (only-in "private/types.rkt" callback? trainer?))

(provide (all-from-out "private/trainer-forms.rkt")
         define-callback
         define-field
         define-field*
         define-forward
         define-trainer
         (contract-out [callback? (-> any/c boolean?)]
                       [trainer? (-> any/c boolean?)]))

(define-syntax define-trainer trainer-definition)
(define-syntax define-callback callback-definition)
