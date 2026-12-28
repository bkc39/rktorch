#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/match match)
                     (only-in racket/stxparam-exptime syntax-parameter-value)
                     (only-in syntax/define normalize-definition)
                     (only-in syntax/free-vars free-vars)
                     (only-in syntax/kerncase kernel-form-identifier-list)
                     ;; whole-module on purpose: the expansion needs bindings
                     ;; only-in would strip
                     syntax/parse/pre
                     (only-in "entry-syntax.rkt" with-mode-transformer))
         (only-in racket/stxparam syntax-parameterize)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "captured.rkt" check-captured! check-closures!)
         "constructor-scope.rkt"
         (only-in "layer-core.rkt" with-mode))

(provide constructor-body
         on-instance)

(begin-for-syntax
  (define (defines-syntax? parts)
    (for/or ([part (in-list parts)])
      (syntax-parse part
        #:literals (define-syntaxes)
        [(define-syntaxes . _) #t]
        [_ #f])))

  (define (partially-expanded form [stops '()])
    (local-expand form (list (gensym)) (append stops (kernel-form-identifier-list))))

  (define (mentioned s expanded)
    (for*/list ([id (in-list (free-vars expanded))]
                [v (in-list (scope-closed-over s))]
                #:when (free-identifier=? id (variable-id v)))
      v))

  (define (used-parts entry)
    (match entry
      [(cons v user) (list (variable-name v) (variable-id v) user)]))

  (define (real-ids ids)
    (define with-scope (make-syntax-introducer))
    (map with-scope ids)))

(define-syntax (constructor-body stx)
  (syntax-parse stx
    [(_ #:definer definer:id
        #:owner owner:id
        #:arguments (argument:id ...)
        #:fields ([field:id reader:id writer:id] ...)
        #:captured captured-of:id
        #:codes ([code:id functions:id name:id procedure:expr] ...)
        #:build build:expr
        form ...)
     #'(letrec-syntaxes ([(scope) (make-scope (quote-syntax scope) 'definer 'owner
                                              (quote-syntax captured-of))])
         (let-syntaxes ([(argument)
                         (argument-variable (quote-syntax argument) (quote-syntax scope))]
                        ...)
           (let ()
             (constructor-form scope form) ...
             (instance scope
                       ([field reader writer] ...)
                       ([code functions name procedure] ...)
                       build))))]))

(define-syntax (constructor-form stx)
  (syntax-parse stx
    #:literals (define)
    [(_ scope:id (define name:id value:expr))
     #'(define-variables scope (name) value)]
    [(_ scope:id (~and form (define (_ . _) _:expr ...+)))
     (define-values (name function) (normalize-definition #'form #'lambda #f #t))
     #`(define-function scope #,name #,(syntax-property function 'inferred-name (syntax-e name)))]
    [(_ scope:id form)
     #:with expanded (partially-expanded #'form (list #'define))
     (syntax-parse #'expanded
       #:literals (begin define define-values)
       [(begin part ...)
        #:when (defines-syntax? (attribute part))
        #'(begin (closed-over-form scope part) ...)]
       [(begin part ...) #'(begin (constructor-form scope part) ...)]
       [(~or* (define _:id _:expr) (define (_ . _) _:expr ...+))
        #'(constructor-form scope expanded)]
       [(define-values (name:id ...) value) #'(define-variables scope (name ...) value)]
       [other #'other])]))

(define-syntax (defining-value stx)
  (syntax-parse stx
    [(_ scope:id index value:expr)
     (define s (scope-of #'scope))
     (define complete
       #'(syntax-parameterize ([contexts (defining (quote-syntax scope) 'index)]) value))
     (cond
       [(null? (scope-closed-over s)) complete]
       [else
        (define expanded (local-expand complete 'expression '()))
        (add-uses! s (syntax-e #'index) (mentioned s expanded))
        expanded])]))

(define-syntax (define-variables stx)
  (syntax-parse stx
    [(_ scope:id (name:id ...) value:expr)
     #:with index (add-definition! (scope-of #'scope))
     #:with (bound ...) (map syntax-local-identifier-as-binding (attribute name))
     #:with (real ...) (real-ids (attribute bound))
     #'(begin
         (define-values (real ...) (defining-value scope index value))
         (define-syntaxes (bound ...)
           (values (body-variable (quote-syntax real) (quote-syntax scope) 'index) ...)))]))

(define-syntax (define-function stx)
  (syntax-parse stx
    [(_ scope:id name:id function:expr)
     #:with index (add-definition! (scope-of #'scope) #:function? #t)
     #:with bound (syntax-local-identifier-as-binding #'name)
     #:with (real) (real-ids (list #'bound))
     #'(begin
         (define-values (real)
           (syntax-parameterize
               ([with-mode (deferring (quote-syntax scope) 'index
                                      (syntax-parameter-value (quote-syntax with-mode)))])
             (defining-value scope index function)))
         (define-syntaxes (bound)
           (body-variable (quote-syntax real) (quote-syntax scope) 'index
                          (quote-syntax function))))]))

(define-syntax (closed-over-form stx)
  (syntax-parse stx
    [(_ scope:id form)
     (syntax-parse (partially-expanded #'form)
       #:literals (begin define-values)
       [(begin part ...) #'(begin (closed-over-form scope part) ...)]
       [(define-values (name:id ...) value)
        #:with index (add-definition! (scope-of #'scope))
        #'(begin
            (define-values (name ...) (defining-value scope index value))
            (define-syntaxes ()
              (begin (close-over! (quote-syntax name) (quote-syntax scope) 'index) ...
                     (values))))]
       [other #'other])]))

(define (functions-of self makers)
  (cond
    [(eqv? (vector-length makers) 0) makers]
    [else
     (define functions (make-vector (vector-length makers) #f))
     (for ([make (in-vector makers)] [i (in-naturals)])
       (vector-set! functions i (make self functions)))
     functions]))

(define-syntax-parse-rule (on-instance code:id self:id makers:id body:expr)
  (let ([functions (functions-of self makers)])
    (within-instance code self functions body)))

(define-syntax (within-instance stx)
  (syntax-parse stx
    [(_ code:id self:id functions:id body:expr)
     #'(syntax-parameterize
           ([contexts (running-on (quote-syntax code) (quote-syntax self)
                                  (quote-syntax functions))]
            [with-mode (with-mode-transformer (quote-syntax self))])
         body)]))

(define-syntax (function-table stx)
  (syntax-parse stx
    [(_ code:id made:id ...)
     (match (list-tail (code-functions (syntax-local-value #'code)) (length (attribute made)))
       ['() #'(vector made ...)]
       [(cons v _)
        #`(let-values ([(next) (lambda (self functions)
                                 (within-instance code self functions #,(variable-source v)))])
            (function-table code made ... next))])]))

(define-syntax (code-procedure stx)
  (syntax-parse stx
    [(_ scope:id code:id functions:id name:id procedure:expr)
     (define s (scope-of #'scope))
     (define complete
       #'(letrec-syntaxes ([(code) (make-code (quote-syntax scope) 'name)])
           (let-values ([(with-functions) (lambda (functions) procedure)])
             (with-functions (function-table code)))))
     (cond
       [(null? (scope-closed-over s)) complete]
       [else
        (define expanded (local-expand complete 'expression '()))
        (for ([v (in-list (mentioned s expanded))])
          (use-closed-over! s v (syntax-e #'name)))
        expanded])]))

(define-syntax (instance stx)
  (syntax-parse stx
    [(_ scope:id ([field:id reader:id writer:id] ...) (code ...) build:expr)
     (define s (scope-of #'scope))
     (for ([id (in-list (attribute field))]
           [reader (in-list (attribute reader))]
           [writer (in-list (attribute writer))])
       (declare-field! id s reader writer))
     (with-syntax ([(procedure ...) (generate-temporaries #'(code ...))])
       #'(let-values ([(procedure) (code-procedure scope . code)] ...)
           (built scope (field ...) build procedure ...)))]))

(define-syntax (built stx)
  (syntax-parse stx
    [(_ scope:id (field:id ...) build:expr procedure:id ...)
     #:do [(define s (scope-of #'scope))
           (define refused (refused-function s))
           (when refused (raise refused))
           (sealed! s)
           (define fields (map syntax-local-value (attribute field)))
           (define captured (scope-captured s))
           (define closed-over (scope-used-closed-over s))
           (define-values (nodes graph)
             (uses-graph (append (map car captured) (map car closed-over) fields)))
           (define starts (length (append captured closed-over fields)))]
     #:with owner (scope-owner s)
     #:with (value ...) (map variable-id fields)
     #:with ((name real user) ...) (map used-parts captured)
     #:with ((closed-name closed-real closed-user) ...) (map used-parts closed-over)
     #:with (check ...)
     #`(#,@(if (null? captured)
               '()
               (list #'(check-captured! 'owner '(name ...) '(user ...) captured fields)))
        #,@(if (null? closed-over)
               '()
               (list #'(check-captured! 'owner '(closed-name ...) '(closed-user ...)
                                        (vector closed-real ...) '())))
        #,@(if (andmap null? (map cdr graph))
               '()
               (list #`(check-closures! 'owner #,starts '#,(list->vector graph)
                                        (vector #,@(map variable-id nodes)) fields))))
     #'(let ([fields (list value ...)]
             [captured (vector real ...)])
         check ...
         (build '(name ...) captured procedure ... value ...))]))
