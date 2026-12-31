#lang racket/base

(require (for-template racket/base
                       (only-in "body-forms.rkt" define-forward define-on-move)
                       (only-in "layer-core.rkt" prop:on-move))
         (only-in racket/list append-map)
         (only-in racket/match match)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" entry-formals)
         (only-in "definer-expansion.rkt" accessors-methods code-body instance-definition region)
         (only-in "definer-forms.rkt"
                  check-body-forms check-options-first constructor-form-definitions
                  constructor-form? constructor-header declared-fields definer-options
                  find-later-body later-body later-body-contents parse-constructor-form))

(provide layer-definition)

(define (parse-layer-form form arguments)
  (syntax-parse form
    #:literals (define-forward define-on-move)
    [(define-forward ~! (~and formals (~var _ (entry-formals "forward"))) body:expr ...+)
     (later-body 'define-forward #'(formals body ...) form)]
    [(define-on-move ~! body:expr ...+)
     (later-body 'define-on-move #'(() (let () body ...)) form)]
    [_ (parse-constructor-form form arguments)]))

(define (body-of kind who forms)
  (match (find-later-body kind forms)
    [#f #f]
    [(app later-body-contents contents)
     (syntax-parse contents
       [(formals body ...)
        (code-body kind who (region kind #f #f) 0 #'formals #'(body ...))])]))

(define (layer-definition stx)
  (syntax-parse stx
    [(_ header:constructor-header option:definer-options form ...)
     #:do [(check-options-first stx (attribute form) '(#:contract #:predicate))
           (define forms
             (for/list ([form (in-list (attribute form))])
               (parse-layer-form form (attribute header.id))))
           (check-body-forms stx forms #:required '(define-forward))
           (define moved (body-of 'define-on-move #'define-on-move forms))]
     (instance-definition
      stx
      #:definer #'define-layer
      #:name #'header.name
      #:arguments (attribute header.id)
      #:formals #'header.formals
      #:contract (attribute option.ctc)
      #:predicate (attribute option.pred)
      #:definitions (append-map constructor-form-definitions (filter constructor-form? forms))
      #:fields (declared-fields forms)
      #:forward (body-of 'define-forward #'header.name forms)
      #:methods (if moved (list moved) '())
      #:properties
      (lambda (a)
        (if moved
            #`(#:property prop:on-move
               (lambda (self) ((hash-ref (#,(accessors-methods a) self) 'define-on-move) self)))
            #'())))]))
