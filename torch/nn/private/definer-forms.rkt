#lang racket/base

(require (for-template racket/base
                       (only-in "body-forms.rkt" define-field define-field*))
         (only-in racket/list append-map check-duplicates)
         (only-in racket/match match)
         ;; whole-module on purpose: the syntax classes need bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" init-formals))

(provide (struct-out constructor-form)
         (struct-out later-body)
         check-body-forms
         check-options-first
         constructor-header
         declared-fields
         definer-options
         find-later-body
         given-twice
         later-body-of?
         parse-constructor-form)

(define-syntax-class constructor-header
  #:description "a constructor header, (name argument ...)"
  #:attributes (name (id 1) formals shapes)
  (pattern (~and (~describe #:opaque "a constructor header, (name argument ...)" (_:id . _))
                 (name:id . (~var arguments (init-formals #f))))
    #:fail-when (check-duplicate-identifier (attribute arguments.id)) "duplicate argument name"
    #:with (id ...) #'(arguments.id ...)
    #:with formals #'arguments.formals
    #:attr shapes (attribute arguments.shapes)))

(define (given-twice options)
  (check-duplicates options eq? #:key syntax-e))

(define-splicing-syntax-class definer-options
  #:description "options"
  #:attributes (ctc pred)
  (pattern (~seq (~or* (~seq (~and option #:contract) ~! given-ctc:expr)
                       (~seq (~and option #:predicate) ~! given-pred:id))
                 ... ~!)
    #:do [(define twice (given-twice (attribute option)))]
    #:fail-when twice (format "~s appears twice" (syntax-e twice))
    #:attr ctc (ormap values (attribute given-ctc))
    #:attr pred (ormap values (attribute given-pred))))

(define-syntax-class field-name
  #:description "a field name"
  (pattern name:id
    #:fail-when (regexp-match? #rx"[.]" (symbol->string (syntax-e #'name)))
    "a field name may not contain a dot; it is one state-dict segment"))

(define-syntax-class (new-field-name arguments)
  #:description "a field name"
  (pattern name:field-name
    #:fail-when (member #'name arguments bound-identifier=?)
    (format (string-append "~a is already a constructor argument; set! it and write"
                           " (define-field ~a), or rename the argument")
            (syntax-e #'name) (syntax-e #'name))))

(define-syntax-class (field-clause arguments)
  #:attributes (name value)
  (pattern (~and (~describe #:opaque "[id expr]" [_:id _:expr])
                 [(~var name (new-field-name arguments)) value])))

(struct constructor-form (fields definitions))

(struct later-body (kind contents stx))

(define (parse-constructor-form form arguments)
  (syntax-parse form
    #:literals (define-field define-field*)
    [(~and (define-field _ _)
           (define-field ~! (~var name (new-field-name arguments)) value:expr))
     (constructor-form (list #'name) (list #'(define name value)))]
    [(define-field ~! name:field-name)
     (constructor-form (list #'name) '())]
    [(define-field* ~! (~var clause (field-clause arguments)) ...)
     #:fail-when (null? (attribute clause)) "expected at least one [id expr]"
     (constructor-form (attribute clause.name)
                       (syntax->list #'((define clause.name clause.value) ...)))]
    [_ (constructor-form '() (list form))]))

(define (check-options-first stx forms options)
  (define misplaced (findf (lambda (form) (keyword? (syntax-e form))) forms))
  (when misplaced
    (define option (syntax-e misplaced))
    (raise-syntax-error
     #f
     (if (memq option options)
         (format "~s comes straight after the header" option)
         (format "~s is not an option of ~a" option (syntax-e (car (syntax-e stx)))))
     stx misplaced)))

(define (declared-fields forms)
  (append-map constructor-form-fields (filter constructor-form? forms)))

(define ((later-body-of? kind) form)
  (and (later-body? form) (eq? (later-body-kind form) kind)))

(define (find-later-body kind forms)
  (findf (later-body-of? kind) forms))

(define (check-body-forms stx forms #:required [required '()] #:repeatable [repeatable '()])
  (define declared-twice (check-duplicates (declared-fields forms) eq? #:key syntax-e))
  (when declared-twice
    (raise-syntax-error
     #f (format "~a is declared twice" (syntax-e declared-twice)) stx declared-twice))
  (match (check-duplicates
          (filter (lambda (form)
                    (and (later-body? form) (not (memq (later-body-kind form) repeatable))))
                  forms)
          eq? #:key later-body-kind)
    [(later-body kind _ repeated)
     (raise-syntax-error #f (format "~a appears twice" kind) stx repeated)]
    [#f (void)])
  (for ([kind (in-list required)] #:unless (find-later-body kind forms))
    (raise-syntax-error #f (format "missing ~a" kind) stx)))
