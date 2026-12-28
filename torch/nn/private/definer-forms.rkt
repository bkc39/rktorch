#lang racket/base

(require (for-template racket/base
                       (only-in "body-forms.rkt" define-field define-field*))
         (only-in racket/function negate)
         (only-in racket/list append-map check-duplicates)
         ;; whole-module on purpose: the syntax classes need bindings only-in
         ;; would strip
         syntax/parse/pre)

(provide (struct-out body-form)
         check-body-forms
         check-options-first
         code-form?
         constructor-form
         constructor-header
         definer-options)

(define-splicing-syntax-class argument
  #:description
  "constructor argument (id, [id default], or #:kw id / #:kw [id default])"
  #:attributes (id (decl 1))
  (pattern id:id
    #:with (decl ...) #'(id))
  (pattern [id:id default:expr]
    #:with (decl ...) #'([id default]))
  (pattern (~seq kw:keyword id:id)
    #:with (decl ...) #'(kw id))
  (pattern (~seq kw:keyword [id:id default:expr])
    #:with (decl ...) #'(kw [id default])))

(define-syntax-class arguments
  #:description "constructor arguments"
  #:attributes ((id 1) formals)
  (pattern (a:argument ... . (~or* () rest:id))
    #:with (id ...) #'(a.id ... (~? rest))
    #:with formals #'((~@ a.decl ...) ... . (~? rest ()))))

(define-syntax-class constructor-header
  #:description "a constructor header, (name argument ...)"
  #:attributes (name (id 1) formals)
  (pattern (name:id . args:arguments)
    #:with (id ...) #'(args.id ...)
    #:with formals #'args.formals))

(define-splicing-syntax-class definer-options
  #:attributes (ctc pred)
  (pattern (~seq (~alt (~optional (~seq #:contract ctc:expr))
                       (~optional (~seq #:predicate pred:id)))
                 ...)))

(define-syntax-class field-name
  #:description "a field name"
  (pattern name:id
    #:fail-when (regexp-match? #rx"[.]" (symbol->string (syntax-e #'name)))
    "a field name may not contain a dot; it is one state-dict segment"))

(define (id-and-value? clause)
  (syntax-parse clause
    [[_:id _:expr] #t]
    [_ #f]))

(struct body-form (kind fields definitions stx))

(define (check-not-argument name arguments)
  (when (member name arguments bound-identifier=?)
    (define id (syntax-e name))
    (raise-syntax-error
     'define-field
     (format (string-append "~a is already a constructor argument; set! it and write"
                            " (define-field ~a), or rename the argument")
             id id)
     name)))

(define (constructor-form form arguments)
  (syntax-parse form
    #:literals (define-field define-field*)
    [(define-field ~! name:field-name (~optional value:expr))
     (when (attribute value) (check-not-argument #'name arguments))
     (body-form 'field (list #'name) (syntax->list #'((~? (define name value)))) form)]
    [(define-field* ~! clause ...)
     #:fail-when (null? (attribute clause)) "expected at least one [id expr]"
     #:fail-when (findf (negate id-and-value?) (attribute clause)) "expected [id expr]"
     #:with ([name:field-name value] ...) #'(clause ...)
     (for ([name (in-list (attribute name))])
       (check-not-argument name arguments))
     (body-form 'field (attribute name) (syntax->list #'((define name value) ...)) form)]
    [_ (body-form 'constructor '() (list form) form)]))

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

(define (check-body-forms stx forms #:required [required '()])
  (define fields (append-map body-form-fields forms))
  (define declared-twice (check-duplicates fields eq? #:key syntax-e))
  (when declared-twice
    (raise-syntax-error
     #f (format "~a is declared twice" (syntax-e declared-twice)) stx declared-twice))
  (define codes (filter code-form? forms))
  (define repeated (check-duplicates codes eq? #:key body-form-kind))
  (when repeated
    (raise-syntax-error
     #f (format "~a appears twice" (body-form-kind repeated)) stx (body-form-stx repeated)))
  (for ([kind (in-list required)])
    (unless (findf (lambda (form) (eq? (body-form-kind form) kind)) codes)
      (raise-syntax-error #f (format "missing ~a" kind) stx))))

(define (code-form? form)
  (not (memq (body-form-kind form) '(field constructor))))
