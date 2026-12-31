#lang racket/base

(require (only-in racket/list append-map splitf-at)
         (only-in racket/match match)
         (only-in resyntax/base define-refactoring-rule define-refactoring-suite)
         ;; whole-module on purpose: the patterns need bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in torch/nn define-field define-field* define-layer))

(provide layer-rules)

(define (field-clauses form)
  (syntax-parse form
    #:literals (define-field define-field*)
    [(define-field name:id value:expr) (list #'[name value])]
    [(define-field* [name:id value:expr] ...) (syntax->list #'([name value] ...))]
    [_ #f]))

(define (adjacent-fields-joined forms)
  (define-values (fields others) (splitf-at forms field-clauses))
  (define joined
    (match fields
      [(list _ _ _ ...) (list #`(define-field* #,@(append-map field-clauses fields)))]
      [_ fields]))
  (match others
    ['() joined]
    [(cons other more) (append joined (list other) (adjacent-fields-joined more))]))

(define-refactoring-rule adjacent-define-field-to-define-field*
  #:description "Write adjacent fields as one `define-field*`."
  #:literals (define-layer)
  (define-layer header form ...)
  #:with (joined ...) (adjacent-fields-joined (attribute form))
  #:when (< (length (attribute joined)) (length (attribute form)))
  (define-layer header joined ...))

(define-refactoring-suite layer-rules
  #:rules (adjacent-define-field-to-define-field*))
