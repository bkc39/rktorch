#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list append-map index-of remove-duplicates)
                     (only-in racket/match match match-define)
                     (only-in racket/stxparam-exptime syntax-parameter-value)
                     (only-in syntax/free-vars free-vars)
                     ;; whole-module on purpose: the expansion needs bindings
                     ;; only-in would strip
                     syntax/parse/pre
                     (only-in threading ~>))
         (only-in racket/stxparam define-syntax-parameter syntax-parameterize)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "layer-core.rkt" layer-mode with-mode)
         (only-in "layer-fields.rkt" write-field!))

(provide constructor-value
         on-instance
         with-methods
         (for-syntax add-definition!
                     argument-variable
                     capture
                     capture-variable
                     check-unused-functions
                     declare-field!
                     declare-shared!
                     declare-syntax!
                     defined-function
                     defined-variable
                     make-scope
                     reachable
                     run
                     run-use
                     run-use-run
                     run-variable
                     scope-captures
                     scope-of
                     scope-owner
                     seal!
                     variable-assigned-later?
                     variable-function?
                     variable-id
                     variable-name
                     variable-uses))

(define-syntax-parameter contexts '())

(begin-for-syntax
  (struct scope (id definer owner captured-ref later-context definitions
                    [functions #:mutable] [shared #:mutable] [syntax-names #:mutable]
                    [captures #:mutable] [sealed? #:mutable]))
  (struct definition ([uses #:mutable]))
  (struct use (variable kind depth))
  (struct run (variable called?) #:transparent)
  (struct run-use (kind run later?) #:transparent)
  (struct capture (variable user))
  (struct field (reader writer))
  (struct region (scope name context read-only [functions #:mutable]))
  (struct in-constructor (region methods))
  (struct in-later-body (region methods self))

  (struct variable (id scope index source
                       [field #:mutable] [assigned-later? #:mutable] [mentioned? #:mutable])
    #:property prop:set!-transformer
    (lambda (self stx)
      (syntax-parse stx
        #:literals (set!)
        [(set! id:id value:expr) (assignment self stx #'id #'value)]
        [(set! . _) (raise-syntax-error #f "bad syntax" stx)]
        [(_ . arguments) (datum->syntax stx (cons (reference self 'call) #'arguments) stx stx)]
        [_:id (reference self 'read)])))

  (define (variable-name v) (syntax-e (variable-id v)))

  (define (variable-function? v) (and (variable-source v) #t))

  (define (scope-of id) (syntax-local-value id))

  (define (make-scope id definer owner captured-ref later-context)
    (scope id definer owner captured-ref later-context (make-hasheqv) '() '() '() '() #f))

  (define (add-definition! scope-id)
    (define definitions (scope-definitions (scope-of scope-id)))
    (define index (hash-count definitions))
    (hash-set! definitions index (definition '()))
    index)

  (define (definition-ref s index) (hash-ref (scope-definitions s) index #f))

  (define (variable-definition v) (definition-ref (variable-scope v) (variable-index v)))

  (define (declare-syntax! id scope-id)
    (define s (scope-of scope-id))
    (set-scope-syntax-names! s (cons id (scope-syntax-names s))))

  (define (declare-shared! id scope-id index)
    (define s (scope-of scope-id))
    (set-scope-shared! s (cons (defined-variable id scope-id index) (scope-shared s))))

  (define (defined-variable id scope-id index)
    (variable id (scope-of scope-id) index #f #f #f #f))

  (define (argument-variable id scope-id)
    (defined-variable id scope-id (add-definition! scope-id)))

  (define (defined-function id scope-id source)
    (define s (scope-of scope-id))
    (define v (variable id s (add-definition! scope-id) source #f #f #f))
    (set-scope-functions! s (append (scope-functions s) (list v)))
    v)

  (define (declare-field! id scope-id reader writer assigned-later?)
    (define s (scope-of scope-id))
    (define (refuse problem)
      (raise-syntax-error 'define-field (format "~a ~a" (syntax-e id) problem) id))
    (define v (syntax-local-value id (lambda () #f)))
    (define with-syntax-names (append (map variable-id (scope-shared s)) (scope-syntax-names s)))
    (cond
      [(and (variable? v) (eq? (variable-scope v) s))
       (set-variable-field! v (field reader writer))
       (when assigned-later?
         (set-variable-assigned-later?! v #t))
       v]
      [(member id with-syntax-names free-identifier=?)
       (refuse "is defined by a form that defines syntax, which a field cannot name; use define")]
      [else (refuse "is not a constructor argument or a definition in the body")]))

  (define (within s context)
    (cons (cons s context) (syntax-parameter-value #'contexts)))

  (define (context-of s)
    (match (assq s (syntax-parameter-value #'contexts))
      [(cons _ context) context]
      [#f (in-constructor #f #f)]))

  (define (constructing scope-id region-id methods)
    (within (scope-of scope-id)
            (in-constructor (and region-id (syntax-local-value region-id)) methods)))

  (define (make-region scope-id name context read-only)
    (region (scope-of scope-id) name context read-only '()))

  (define (in-context context argument body)
    (syntax-parse context
      [#f body]
      [(form ...) #`(form ... #,argument #,body)]))

  (define (running-on region-id self methods)
    (define r (syntax-local-value region-id))
    (within (region-scope r) (in-later-body r methods self)))

  (define (capture-index! v user)
    (define s (variable-scope v))
    (define captures (scope-captures s))
    (cond
      [(index-of (map capture-variable captures) v eq?)]
      [(scope-sealed? s)
       (raise-syntax-error (scope-definer s) "used after the instance was built" (variable-id v))]
      [else
       (set-scope-captures! s (append captures (list (capture v user))))
       (length captures)]))

  (define (method-index! v r)
    (define functions (region-functions r))
    (set-variable-mentioned?! v #t)
    (or (index-of functions v eq?)
        (begin (set-region-functions! r (append functions (list v)))
               (length functions))))

  (define (marked stx v kind)
    (syntax-property stx 'constructor-use (cons v kind)))

  (define (mark-in s stx)
    (match (syntax-property stx 'constructor-use)
      [(and mark (cons v _)) #:when (eq? (variable-scope v) s) mark]
      [_ #f]))

  (define (reference v kind)
    (match (context-of (variable-scope v))
      [(in-later-body r methods self)
       (cond
         [(variable-field v) => (lambda (f) #`(#,(field-reader f) #,self))]
         [(variable-function? v) #`(vector-ref #,methods #,(method-index! v r))]
         [else
          (captured-reference v r self)])]
      [(in-constructor r methods)
       (cond
         [(not (variable-function? v)) (marked (variable-id v) v kind)]
         [r (marked #`(vector-ref #,methods #,(method-index! v r)) v kind)]
         [else #`(constructor-value #,(scope-id (variable-scope v)) #f #,(variable-id v))])]))

  (define (captured-reference v r self)
    #`(vector-ref (#,(scope-captured-ref (variable-scope v)) #,self)
                  #,(capture-index! v (region-name r))))

  (define (assignment v stx id value)
    (define s (variable-scope v))
    (match (context-of s)
      [(in-later-body (? region-read-only r) _ _)
       (refuse-assignment r stx id (if (variable-field v) "field" "constructor variable"))]
      [(in-later-body r _ self)
       (match (variable-field v)
         [(field reader writer)
          (set-variable-assigned-later?! v #t)
          #`(write-field! '#,(scope-owner s) #,self '#,(variable-name v)
                          #,reader #,writer #,value)]
         [#f (refuse-assignment r stx id)])]
      [(in-constructor _ _)
       (when (variable-function? v)
         (raise-syntax-error
          (scope-definer s)
          (format "cannot set! ~a, a function defined in the body" (syntax-e id)) stx id))
       (marked #`(set! #,(variable-id v) #,value) v 'assign)]))

  (define (refuse-assignment r stx id [kind "constructor variable"])
    (raise-syntax-error
     (region-name r)
     (match (region-read-only r)
       [#f (format "cannot set! the constructor variable ~a; declare it with define-field"
                   (syntax-e id))]
       [body (format "~a cannot set! a ~a" body kind)])
     stx id))

  (define (shared-in s expanded)
    (for*/list ([id (in-list (free-vars expanded))]
                [v (in-list (scope-shared s))]
                #:when (free-identifier=? id (variable-id v)))
      v))

  (define (check-assignments r expanded)
    (define shared (map variable-id (scope-shared (region-scope r))))
    (let loop ([stx expanded])
      (syntax-parse stx
        #:literals (set! quote quote-syntax)
        [((~or* quote quote-syntax) . _) (void)]
        [(set! id:id _)
         #:when (member #'id shared free-identifier=?)
         (refuse-assignment r (datum->syntax #f (list 'set! #'id '...) #'id) #'id)]
        [(first . rest) (loop #'first) (loop #'rest)]
        [_ (void)])))

  (define (record-uses! s d expanded)
    (define (record! d v kind depth)
      (when d
        (set-definition-uses! d (cons (use v kind depth) (definition-uses d)))))
    (define (shared-variable id)
      (findf (lambda (v) (free-identifier=? id (variable-id v))) (scope-shared s)))
    (let walk ([stx expanded] [d d] [depth 0])
      (syntax-parse stx
        #:literals (#%plain-app #%plain-lambda case-lambda letrec-values quote quote-syntax set!)
        [_
         #:do [(define mark (mark-in s stx))]
         #:when mark
         (match-define (cons v kind) mark)
         (record! d v kind depth)
         (syntax-parse stx
           #:literals (set!)
           [(set! _ value) (walk #'value (variable-definition v) 0)]
           [_ (void)])]
        [name:id
         (define v (shared-variable #'name))
         (when v
           (record! d v 'read depth))]
        [((~or* quote quote-syntax) . _) (void)]
        [(#%plain-lambda _ . body) (walk #'body d (add1 depth))]
        [(case-lambda [_ . body] ...)
         (for ([body (in-list (attribute body))])
           (walk body d (add1 depth)))]
        [(#%plain-app (letrec-values ([(loop:id) (#%plain-lambda _ . body)]) started:id) . arguments)
         #:when (free-identifier=? #'loop #'started)
         (walk #'body d depth)
         (walk #'arguments d depth)]
        [(first . rest)
         (walk #'first d depth)
         (walk #'rest d depth)]
        [_ (void)])))

  (define (reachable starts next)
    (let loop ([pending starts] [seen '()])
      (match pending
        ['() (reverse seen)]
        [(cons v more)
         (if (member v seen)
             (loop more seen)
             (loop (append (next v) more) (cons v seen)))])))

  (define (run-uses r)
    (match-define (run v called?) r)
    (for/list ([u (in-list (reverse (definition-uses (variable-definition v))))])
      (match-define (use used kind depth) u)
      (define later? (> depth (if called? 1 0)))
      (run-use kind (run used (and (eq? kind 'call) (not later?))) later?)))

  (define (of-function? u)
    (~> u run-use-run run-variable variable-function?))

  (define (variable-uses r)
    (define (functions-run r)
      (map run-use-run (filter of-function? (run-uses r))))
    (define uses (append-map run-uses (reachable (list r) functions-run)))
    (remove-duplicates (filter (lambda (u) (not (of-function? u))) uses)))

  (define (check-unused-functions s)
    (for ([v (in-list (scope-functions s))] #:unless (variable-mentioned? v))
      (local-expand #`(checked-function #,(scope-id s) #,(variable-id v)) 'expression '())))

  (define (seal! s)
    (set-scope-sealed?! s #t))

  (define ((with-mode-transformer self-id) stx)
    (syntax-parse stx
      [(_ id:id body:expr ...+)
       #`(let ([id (layer-mode #,self-id)]) body ...)]
      [(_ body:expr ...+)
       #`(let ([#,(datum->syntax stx 'mode) (layer-mode #,self-id)])
           body ...)])))

(define (instance-methods self makers argument)
  (cond
    [(eqv? (vector-length makers) 0) makers]
    [else
     (define methods (make-vector (vector-length makers) #f))
     (for ([make (in-vector makers)] [i (in-naturals)])
       (vector-set! methods i (make self methods argument)))
     methods]))

(define-syntax-parse-rule (on-instance region:id self:id makers:id argument:expr body:expr)
  (let* ([given argument]
         [methods (instance-methods self makers given)])
    (within-instance region self methods given body)))

(define-syntax (within-instance stx)
  (syntax-parse stx
    [(_ region:id self:id methods:id argument:id body:expr)
     #:do [(define r (syntax-local-value #'region))
           (define s (region-scope r))]
     #:with placed (in-context (region-context r) #'argument #'body)
     #:with complete
     #'(syntax-parameterize
           ([contexts (running-on (quote-syntax region) (quote-syntax self) (quote-syntax methods))]
            [with-mode (with-mode-transformer (quote-syntax self))])
         placed)
     (cond
       [(null? (scope-shared s)) #'complete]
       [else
        (define expanded (local-expand #'complete 'expression '()))
        (check-assignments r expanded)
        (define shared (shared-in s expanded))
        #`(let-values #,(for/list ([v (in-list shared)])
                          #`[(#,(syntax-local-introduce (variable-id v)))
                             #,(captured-reference v r #'self)])
            #,expanded)])]))

(define-syntax (within-constructor stx)
  (syntax-parse stx
    [(_ scope:id region methods index value:expr)
     #:do [(define s (scope-of #'scope))
           (define-values (expanded opaque)
             (syntax-local-expand-expression
              #'(syntax-parameterize
                    ([contexts (constructing (quote-syntax scope) region methods)])
                  value)))
           (record-uses! s (definition-ref s (syntax-e #'index)) expanded)]
     opaque]))

(define-syntax-parse-rule (with-methods scope:id (name:id context read-only) region:id makers:id
                                          value:expr)
  (letrec-syntaxes ([(region) (make-region (quote-syntax scope) 'name
                                           (quote-syntax context) 'read-only)])
    (let-values ([(run) (lambda (makers) value)])
      (run (method-table scope region)))))

(define-syntax (method-table stx)
  (syntax-parse stx
    [(_ _ region:id made:id ...)
     #:when (= (length (attribute made)) (length (region-functions (syntax-local-value #'region))))
     #'(vector made ...)]
    [(_ scope:id region:id made:id ...)
     #:do [(define r (syntax-local-value #'region))
           (define v (list-ref (region-functions r) (length (attribute made))))]
     #:with source (variable-source v)
     #:with index (variable-index v)
     #:with method (if (eq? (region-name r) 'constructor)
                       #'(within-constructor
                          scope (quote-syntax region) (quote-syntax methods) index source)
                       #'(within-instance region self methods argument source))
     #'(let-values ([(next) (lambda (self methods argument) method)])
         (method-table scope region made ... next))]))

(define-syntax (constructor-value stx)
  (syntax-parse stx
    [(_ scope:id index value:expr)
     #:when (null? (scope-functions (scope-of #'scope)))
     #'(within-constructor scope #f #f index value)]
    [(_ scope:id index value:expr)
     #'(with-methods scope (constructor #f #f) region makers
         (let ([methods (instance-methods #f makers #f)])
           (within-constructor scope (quote-syntax region) (quote-syntax methods) index value)))]))

(define-syntax (checked-function stx)
  (syntax-parse stx
    [(_ scope:id function:id)
     #:with placed (in-context (scope-later-context (scope-of #'scope)) #'self
                               #'(constructor-value scope #f function))
     #'(lambda (self)
         (syntax-parameterize ([with-mode (with-mode-transformer (quote-syntax self))])
           placed))]))
