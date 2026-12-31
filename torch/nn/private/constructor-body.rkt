#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list index-of)
                     (only-in racket/match match match-define match-lambda)
                     (only-in syntax/define normalize-definition)
                     (only-in syntax/kerncase kernel-form-identifier-list)
                     ;; whole-module on purpose: the expansion needs bindings
                     ;; only-in would strip
                     syntax/parse/pre)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "captured.rkt" check-captured! check-closures!)
         ;; whole-module on purpose: the expansion runs on its full export set
         "constructor-scope.rkt")

(provide constructor-body
         on-instance)

(begin-for-syntax
  (define-syntax-class syntax-definition
    #:literals (define-syntaxes)
    (pattern (define-syntaxes . _)))

  (define (partially-expanded form [stops '()])
    (local-expand form (list (gensym)) (append stops (kernel-form-identifier-list))))

  (define (storage-ids ids)
    (map (make-syntax-introducer) ids))

  (define (named-value name value)
    (syntax-property value 'inferred-name (syntax-e name)))

  (define (captured-check owner captures exempt?)
    (match captures
      ['() #'()]
      [(list (capture variables users) ...)
       #`((check-captured! '#,owner '#,(map variable-name variables) '#,users captured fields #,exempt?))]))

  (define (closure-check owner starts value-of exempt?)
    (define start-runs (for/list ([v (in-list starts)]) (run v #f)))
    (define nodes
      (reachable start-runs (lambda (r) (map run-use-run (variable-uses r)))))
    (define (index r) (index-of nodes r))
    (define graph
      (for/list ([r (in-list nodes)])
        (match-define (run v _) r)
        (list (variable-name v)
              (variable-function? v)
              (variable-assigned-later? v)
              (for/list ([u (in-list (variable-uses r))])
                (match-define (run-use kind used later?) u)
                (list kind (index used) later?)))))
    (cond
      [(andmap (match-lambda [(list _ _ _ '()) #t] [_ #f]) graph) #'()]
      [else
       #`((check-closures! '#,owner '#,(map index start-runs) '#,(list->vector graph)
                           (vector #,@(map (lambda (r) (value-of (run-variable r))) nodes))
                           fields
                           #,exempt?))])))

(define-syntax (constructor-body stx)
  (syntax-parse stx
    [(_ #:definer definer:id
        #:owner owner:id
        #:arguments (argument:id ...)
        #:fields (field ...)
        #:captured captured-ref:id
        #:later-context later-context
        #:later-bodies (later ...)
        #:exempt exempt?
        #:build build:expr
        form ...)
     #'(letrec-syntaxes ([(scope) (make-scope (quote-syntax scope) 'definer 'owner
                                              (quote-syntax captured-ref)
                                              (quote-syntax later-context))])
         (let-syntaxes ([(argument)
                         (argument-variable (quote-syntax argument) (quote-syntax scope))]
                        ...)
           (let ()
             (constructor-code scope form) ...
             (declare-fields scope (field ...) (later ...) exempt? build))))]))

(define-syntax (constructor-code stx)
  (syntax-parse stx
    #:literals (define)
    [(_ scope:id (define name:id value:expr))
     #'(define-variables scope (name) value)]
    [(_ scope:id (~and form (define (_ . _) _:expr ...+)))
     #:do [(define-values (name function) (normalize-definition #'form #'lambda #f #t))]
     #`(define-function scope #,name #,(named-value name function))]
    [(_ scope:id form)
     #:with expanded (partially-expanded #'form (list #'define))
     (syntax-parse #'expanded
       #:literals (begin define define-values)
       [(begin _ ... _:syntax-definition . _) #'(shared-code scope expanded)]
       [(begin part ...) #'(begin (constructor-code scope part) ...)]
       [(~or* (define _:id _:expr) (define (_ . _) _:expr ...+))
        #'(constructor-code scope expanded)]
       [(define-values (name:id ...) value) #'(define-variables scope (name ...) value)]
       [_:syntax-definition #'(syntax-code scope expanded)]
       [_ #'(#%expression (constructor-value scope #f expanded))])]))

(define-syntax-parse-rule (syntax-code scope:id (definer (name:id ...) value))
  (begin
    (definer (name ...) value)
    (define-syntaxes ()
      (begin (declare-syntax! (quote-syntax name) (quote-syntax scope)) ... (values)))))

(define-syntax (shared-code stx)
  (syntax-parse stx
    [(_ scope:id form)
     #:with expanded (partially-expanded #'form)
     (syntax-parse #'expanded
       #:literals (begin define-values)
       [(begin part ...) #'(begin (shared-code scope part) ...)]
       [(define-values (name:id ...) value)
        #:with index (add-definition! #'scope)
        #'(begin
            (define-values (name ...) (constructor-value scope index value))
            (define-syntaxes ()
              (begin (declare-shared! (quote-syntax name) (quote-syntax scope) 'index) ...
                     (values))))]
       [_:syntax-definition #'(syntax-code scope expanded)]
       [_ #'(#%expression (constructor-value scope #f expanded))])]))

(define-syntax (define-variables stx)
  (syntax-parse stx
    [(_ scope:id (name:id ...) value:expr)
     #:with index (add-definition! #'scope)
     #:with (bound ...) (map syntax-local-identifier-as-binding (attribute name))
     #:with (storage ...) (storage-ids (attribute bound))
     #:with named (syntax-parse #'(name ...)
                    [(only) (named-value #'only #'value)]
                    [_ #'value])
     #'(begin
         (define-values (storage ...) (constructor-value scope index named))
         (define-syntaxes (bound ...)
           (values (defined-variable (quote-syntax storage) (quote-syntax scope) 'index) ...)))]))

(define-syntax (define-function stx)
  (syntax-parse stx
    [(_ scope:id name:id function:expr)
     #:with bound (syntax-local-identifier-as-binding #'name)
     #'(define-syntaxes (bound)
         (defined-function (quote-syntax bound) (quote-syntax scope) (quote-syntax function)))]))

(define-syntax (declare-fields stx)
  (syntax-parse stx
    [(_ scope:id
        ([field:id reader:id writer:id assigned-later?:boolean] ...)
        ([region:id makers:id spec procedure:expr] ...)
        exempt?:id
        build:expr)
     #:do [(define fields
             (for/list ([id (in-list (attribute field))]
                        [reader (in-list (attribute reader))]
                        [writer (in-list (attribute writer))]
                        [later? (in-list (attribute assigned-later?))])
               (declare-field! id #'scope reader writer (syntax-e later?))))]
     #:with (function-field ...) (map variable-id (filter variable-function? fields))
     #:with (value ...) (generate-temporaries #'(function-field ...))
     #:with (made ...) (generate-temporaries #'(region ...))
     #'(let-values ([(value) (constructor-value scope #f function-field)] ...)
         (let-values ([(made) (with-methods scope spec region makers procedure)] ...)
           (check-and-build scope (field ...) ([function-field value] ...) exempt? build made ...)))]))

(define-syntax (check-and-build stx)
  (syntax-parse stx
    [(_ scope:id (field:id ...) ([function:id function-value:id] ...)
        exempt?:id build:expr made:id ...)
     #:do [(define s (scope-of #'scope))
           (check-unused-functions s)
           (seal! s)
           (define fields (map syntax-local-value (attribute field)))
           (define captures (scope-captures s))
           (define captured (map capture-variable captures))
           (define (value-of v)
             (or (for/first ([id (in-list (attribute function))]
                             [value (in-list (attribute function-value))]
                             #:when (eq? (syntax-local-value id) v))
                   value)
                 (variable-id v)))]
     #:with (value ...) (map value-of fields)
     #:with (captured-name ...) (map variable-name captured)
     #:with (captured-value ...) (map variable-id captured)
     #:with (check ...)
     #`(#,@(captured-check (scope-owner s) captures #'exempt?)
        #,@(closure-check (scope-owner s) (append captured fields) value-of #'exempt?))
     #'(let ([fields (list value ...)]
             [captured (vector captured-value ...)])
         check ...
         (build '(captured-name ...) captured made ... value ...))]))
