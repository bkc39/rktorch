#lang racket/base

(require (for-template racket/base
                       (only-in racket/contract/base -> any/c contract-out))
         (only-in racket/syntax format-id)
         ;; whole-module on purpose: the syntax classes need bindings only-in
         ;; would strip
         syntax/parse/pre)

(provide contract-export
         contract-placement-problem
         ctor-formal
         entry-formals
         exported-predicate
         forward-formal
         init-formals)

(define (predicate-name name)
  (define downcased
    (for/fold ([acc '()] [prev #f] #:result (reverse acc))
              ([c (in-string (symbol->string (syntax-e name)))])
      (define word-break?
        (and prev
             (char-upper-case? c)
             (or (char-lower-case? prev) (char-numeric? prev))))
      (values (cons (char-downcase c) (if word-break? (cons #\- acc) acc))
              c)))
  (format-id name "~a?" (list->string downcased)))

(define (exported-predicate name predicate)
  (or predicate (predicate-name name)))

(define (contract-placement-problem)
  (and (not (eq? 'module (syntax-local-context)))
       "#:contract is only allowed at module level, since it expands to a `provide`"))

(define (contract-export stx name name? contract predicate) ;; noqa
  (cond
    [contract
     (define problem (contract-placement-problem))
     (when problem
       (raise-syntax-error #f problem stx))
     (define pred-id (exported-predicate name predicate))
     (define alias? (not (eq? (syntax-e pred-id) (syntax-e name?))))
     (with-syntax ([name name] [name? name?] [name/lower pred-id]
                   [contract contract])
       (if alias?
           #'(begin
               (define name/lower (procedure-rename name? 'name/lower)) ;; noqa
               (provide (contract-out [name contract]
                                      [name/lower (-> any/c boolean?)])))
           #'(provide (contract-out [name contract]
                                    [name/lower (-> any/c boolean?)]))))]
    [predicate
     (raise-syntax-error
      #f "#:predicate names the exported predicate and needs #:contract"
      stx predicate)]
    [else #'(begin)]))

(define-syntax-class (argument-keyword rest-keyword?)
  (pattern (~and _:keyword (~not (~and #:rest (~fail #:unless rest-keyword?))))))

(define-splicing-syntax-class (ctor-formal [rest-keyword? #t]) ;; noqa
  #:description
  "constructor formal (id, [id default], or #:kw id / #:kw [id default])"
  (pattern id:id
    #:attr bare? #t
    #:attr shape (list 'positional (syntax-e #'id))
    #:with (decl ...) #'(id))
  (pattern [id:id default:expr]
    #:attr bare? #f
    #:attr shape (list 'positional (syntax-e #'id))
    #:with (decl ...) #'([id default]))
  (pattern (~seq (~var kw (argument-keyword rest-keyword?)) id:id)
    #:attr bare? #f
    #:attr shape (list 'keyword (syntax-e #'kw) (syntax-e #'id))
    #:with (decl ...) #'(kw id))
  (pattern (~seq (~var kw (argument-keyword rest-keyword?)) [id:id default:expr])
    #:attr bare? #f
    #:attr shape (list 'keyword (syntax-e #'kw) (syntax-e #'id))
    #:with (decl ...) #'(kw [id default])))

(define-syntax-class forward-formal ;; noqa
  #:description "forward formal (id or [id : contract])"
  (pattern id:id
    #:attr ctc #f)
  (pattern [id:id (~datum :) c:expr]
    #:attr ctc #'c))

(define-splicing-syntax-class forward-keyword
  #:description "keyword forward formal (#:kw id or #:kw [id default])"
  (pattern (~seq kw:keyword id:id)
    #:with (decl ...) #'(kw id))
  (pattern (~seq kw:keyword [id:id default:expr])
    #:with (decl ...) #'(kw [id default])))

(define-syntax-class (init-formals [rest-keyword? #t])
  #:description (if rest-keyword?
                    "#:init formals: (formal ... [#:rest id]) or (formal ... . id)"
                    "constructor arguments: (argument ...) or (argument ... . id)")
  (pattern (~or* (~and (~fail #:unless rest-keyword?) (f:ctor-formal ... #:rest rest:id))
                 ((~var f (ctor-formal rest-keyword?)) ... . rest:id))
    #:with (id ...) #'(f.id ... rest)
    #:attr shapes (append (attribute f.shape) (list (list 'rest (syntax-e #'rest))))
    #:with formals #'((~@ f.decl ...) ... . rest))
  (pattern ((~var f (ctor-formal rest-keyword?)) ...)
    #:with (id ...) #'(f.id ...)
    #:attr shapes (attribute f.shape)
    #:with formals #'((~@ f.decl ...) ...)))

(define-syntax-class (entry-formals what)
  #:description (format "~a formals" what)
  #:attributes ((id 1) (ctc 1) (kw-decl 1) restarg)
  (pattern ((~alt input:forward-formal kw-input:forward-keyword) ...
            . (~or* () restarg:id))
    #:with (id ...) #'(input.id ...)
    #:attr (ctc 1) (attribute input.ctc)
    #:with (kw-decl ...) #'((~@ kw-input.decl ...) ...)))
