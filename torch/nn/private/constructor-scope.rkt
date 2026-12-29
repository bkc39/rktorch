#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list append-map index-of remove-duplicates)
                     (only-in racket/match match)
                     (only-in racket/stxparam-exptime syntax-parameter-value)
                     (only-in syntax/free-vars free-vars)
                     ;; whole-module on purpose: the expansion needs bindings
                     ;; only-in would strip
                     syntax/parse/pre
                     (only-in "entry-syntax.rkt" with-mode-transformer))
         (only-in racket/stxparam define-syntax-parameter syntax-parameterize)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "layer-core.rkt" with-mode)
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
                     scope-captures
                     scope-of
                     scope-owner
                     seal!
                     variable-assigned-later?
                     variable-assigns
                     variable-function?
                     variable-id
                     variable-name
                     variable-uses))

(define-syntax-parameter contexts '())

(begin-for-syntax
  (struct scope (id definer owner captured-ref definitions
                    [functions #:mutable] [shared #:mutable] [syntax-names #:mutable]
                    [captures #:mutable] [sealed? #:mutable]))
  (struct definition ([uses #:mutable] [assigns #:mutable]))
  (struct capture (variable user))
  (struct field (reader writer))
  (struct region (scope name [functions #:mutable]))
  (struct in-constructor (region methods definition))
  (struct in-later-body (region methods self))

  (struct variable (id scope index source
                       [field #:mutable] [assigned-later? #:mutable] [mentioned? #:mutable])
    #:property prop:set!-transformer
    (lambda (self stx)
      (syntax-parse stx
        #:literals (set!)
        [(set! id:id value:expr) (assignment self stx #'id #'value)]
        [(set! . _) (raise-syntax-error #f "bad syntax" stx)]
        [(_ . arguments) (datum->syntax stx (cons (reference self) #'arguments) stx stx)]
        [_:id (reference self)])))

  (define (variable-name v) (syntax-e (variable-id v)))

  (define (variable-function? v) (and (variable-source v) #t))

  (define (scope-of id) (syntax-local-value id))

  (define (make-scope id definer owner captured-ref)
    (scope id definer owner captured-ref (make-hasheqv) '() '() '() '() #f))

  (define (add-definition! scope-id)
    (define definitions (scope-definitions (scope-of scope-id)))
    (define index (hash-count definitions))
    (hash-set! definitions index (definition '() '()))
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

  (define (declare-field! id scope-id reader writer)
    (define s (scope-of scope-id))
    (define (refuse problem)
      (raise-syntax-error 'define-field (format "~a ~a" (syntax-e id) problem) id))
    (define v (syntax-local-value id (lambda () #f)))
    (define with-syntax-names (append (map variable-id (scope-shared s)) (scope-syntax-names s)))
    (cond
      [(and (variable? v) (eq? (variable-scope v) s))
       (set-variable-field! v (field reader writer))
       v]
      [(member id with-syntax-names free-identifier=?)
       (refuse "is defined by a form that defines syntax, which a field cannot name; use define")]
      [else (refuse "is not a constructor argument or a definition in the body")]))

  (define (within s context)
    (cons (cons s context) (syntax-parameter-value #'contexts)))

  (define (context-of s)
    (match (assq s (syntax-parameter-value #'contexts))
      [(cons _ context) context]
      [#f (in-constructor #f #f #f)]))

  (define (constructing scope-id region-id methods index)
    (define s (scope-of scope-id))
    (within s (in-constructor (and region-id (syntax-local-value region-id))
                              methods
                              (definition-ref s index))))

  (define (assigning scope-id index)
    (define s (scope-of scope-id))
    (match (context-of s)
      [(in-constructor region methods _)
       (within s (in-constructor region methods (definition-ref s index)))]))

  (define (make-region scope-id name) (region (scope-of scope-id) name '()))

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

  (define (reference v)
    (match (context-of (variable-scope v))
      [(in-later-body r methods self)
       (cond
         [(variable-field v) => (lambda (f) #`(#,(field-reader f) #,self))]
         [(variable-function? v) #`(vector-ref #,methods #,(method-index! v r))]
         [else
          (captured-reference v r self)])]
      [(in-constructor r methods d)
       (add-use! d v)
       (cond
         [(not (variable-function? v)) (variable-id v)]
         [r #`(vector-ref #,methods #,(method-index! v r))]
         [else #`(constructor-value #,(scope-id (variable-scope v)) #f #,(variable-id v))])]))

  (define (add-use! d v)
    (when d
      (set-definition-uses! d (cons v (definition-uses d)))))

  (define (captured-reference v r self)
    #`(vector-ref (#,(scope-captured-ref (variable-scope v)) #,self)
                  #,(capture-index! v (region-name r))))

  (define (assignment v stx id value)
    (define s (variable-scope v))
    (match (context-of s)
      [(in-later-body r _ self)
       (match (variable-field v)
         [(field reader writer)
          (set-variable-assigned-later?! v #t)
          #`(write-field! '#,(scope-owner s) #,self '#,(variable-name v)
                          #,reader #,writer #,value)]
         [#f (refuse-assignment r stx id)])]
      [(in-constructor _ _ d)
       (when (variable-function? v)
         (raise-syntax-error
          (scope-definer s)
          (format "cannot set! ~a, a function defined in the body" (syntax-e id)) stx id))
       (when d
         (set-definition-assigns! d (cons v (definition-assigns d))))
       #`(set! #,(variable-id v)
               (syntax-parameterize ([contexts (assigning (quote-syntax #,(scope-id s))
                                                          #,(variable-index v))])
                 #,value))]))

  (define (refuse-assignment r stx id)
    (raise-syntax-error
     (region-name r)
     (format "cannot set! the constructor variable ~a; declare it with define-field" (syntax-e id))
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

  (define (reachable starts next)
    (let loop ([pending starts] [seen '()])
      (match pending
        ['() (reverse seen)]
        [(cons v more)
         (if (memq v seen)
             (loop more seen)
             (loop (append (next v) more) (cons v seen)))])))

  (define (run-by v)
    (define (functions-used v)
      (filter variable-function? (definition-uses (variable-definition v))))
    (map variable-definition (reachable (list v) functions-used)))

  (define (variable-uses v)
    (define used (append-map definition-uses (run-by v)))
    (remove-duplicates (reverse (filter (lambda (u) (not (variable-function? u))) used)) eq?))

  (define (variable-assigns v)
    (remove-duplicates (filter variable-field (append-map definition-assigns (run-by v))) eq?))

  (define (check-unused-functions s)
    (for ([v (in-list (scope-functions s))] #:unless (variable-mentioned? v))
      (local-expand #`(checked-function #,(scope-id s) #,(variable-id v)) 'expression '())))

  (define (seal! s)
    (set-scope-sealed?! s #t)))

(define (instance-methods self makers)
  (cond
    [(eqv? (vector-length makers) 0) makers]
    [else
     (define methods (make-vector (vector-length makers) #f))
     (for ([make (in-vector makers)] [i (in-naturals)])
       (vector-set! methods i (make self methods)))
     methods]))

(define-syntax-parse-rule (on-instance region:id self:id makers:id body:expr)
  (let ([methods (instance-methods self makers)])
    (within-instance region self methods body)))

(define-syntax (within-instance stx)
  (syntax-parse stx
    [(_ region:id self:id methods:id body:expr)
     #:do [(define r (syntax-local-value #'region))
           (define s (region-scope r))]
     #:with complete
     #'(syntax-parameterize
           ([contexts (running-on (quote-syntax region) (quote-syntax self) (quote-syntax methods))]
            [with-mode (with-mode-transformer (quote-syntax self))])
         body)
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
           (define d (definition-ref s (syntax-e #'index)))]
     #:with complete
     #'(syntax-parameterize
           ([contexts (constructing (quote-syntax scope) region methods 'index)])
         value)
     (cond
       [(null? (scope-shared s)) #'complete]
       [else
        (define expanded (local-expand #'complete 'expression '()))
        (for ([v (in-list (shared-in s expanded))])
          (add-use! d v))
        expanded])]))

(define-syntax-parse-rule (with-methods scope:id name:id region:id makers:id value:expr)
  (letrec-syntaxes ([(region) (make-region (quote-syntax scope) 'name)])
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
                       #'(within-instance region self methods source))
     #'(let-values ([(next) (lambda (self methods) method)])
         (method-table scope region made ... next))]))

(define-syntax (constructor-value stx)
  (syntax-parse stx
    [(_ scope:id index value:expr)
     #:when (null? (scope-functions (scope-of #'scope)))
     #'(within-constructor scope #f #f index value)]
    [(_ scope:id index value:expr)
     #'(with-methods scope constructor region makers
         (let ([methods (instance-methods #f makers)])
           (within-constructor scope (quote-syntax region) (quote-syntax methods) index value)))]))

(define-syntax-parse-rule (checked-function scope:id function:id)
  (lambda (self)
    (syntax-parameterize ([with-mode (with-mode-transformer (quote-syntax self))])
      (constructor-value scope #f function))))
