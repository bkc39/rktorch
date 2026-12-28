#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list index-of remove-duplicates)
                     (only-in racket/match match)
                     (only-in racket/stxparam-exptime syntax-parameter-value)
                     ;; whole-module on purpose: the expansion needs bindings
                     ;; only-in would strip
                     syntax/parse/pre)
         (only-in racket/stxparam define-syntax-parameter syntax-parameterize)
         (only-in "layer-fields.rkt" write-field!))

(provide contexts
         (for-syntax add-definition!
                     add-uses!
                     argument-variable
                     body-variable
                     close-over!
                     code-functions
                     declare-field!
                     deferring
                     defining
                     make-code
                     make-scope
                     refused-function
                     running-on
                     scope-captured
                     scope-closed-over
                     scope-of
                     scope-owner
                     scope-used-closed-over
                     sealed!
                     use-closed-over!
                     uses-graph
                     variable-id
                     variable-name
                     variable-source))

(define-syntax-parameter contexts '())

(begin-for-syntax
  (struct scope (id definer owner captured-of definitions
                    [closed-over #:mutable] [used-closed-over #:mutable]
                    [captured #:mutable] [sealed? #:mutable]))
  (struct definition (index function? [uses #:mutable] [failure #:mutable]))
  (struct field (reader writer))
  (struct code (scope name [functions #:mutable]))
  (struct running (code self functions))

  (struct variable (id scope definition source [field #:mutable])
    #:property prop:set!-transformer
    (lambda (self stx)
      (syntax-parse stx
        #:literals (set!)
        [(set! id:id value:expr) (assignment self stx #'id #'value)]
        [(set! . _) (raise-syntax-error #f "bad syntax" stx)]
        [(_ . arguments) (datum->syntax stx (cons (reference self) #'arguments) stx stx)]
        [_:id (reference self)])))

  (define (variable-name v) (syntax-e (variable-id v)))

  (define (scope-of id) (syntax-local-value id))

  (define (make-scope id definer owner captured-of)
    (define s (scope id definer owner captured-of (make-hasheqv) '() '() '() #f))
    (add-definition! s)
    s)

  (define (add-definition! s #:function? [function? #f])
    (define index (hash-count (scope-definitions s)))
    (hash-set! (scope-definitions s) index (definition index function? '() #f))
    index)

  (define (definition-ref s index) (hash-ref (scope-definitions s) index))

  (define (add-uses! s index vs)
    (define d (definition-ref s index))
    (set-definition-uses! d (append vs (definition-uses d))))

  (define (constructor-code s) (definition-ref s 0))

  (define (argument-variable id scope-id)
    (body-variable id scope-id (add-definition! (scope-of scope-id))))

  (define (body-variable id scope-id index [source #f])
    (define s (scope-of scope-id))
    (variable id s (definition-ref s index) source #f))

  (define (close-over! id scope-id index)
    (define s (scope-of scope-id))
    (set-scope-closed-over! s (cons (body-variable id scope-id index) (scope-closed-over s))))

  (define (use-closed-over! s v user)
    (set-scope-used-closed-over!
     s (remove-duplicates (cons (cons v user) (scope-used-closed-over s)) eq? #:key car)))

  (define (declare-field! id s reader writer)
    (define v (syntax-local-value id (lambda () #f)))
    (unless (and (variable? v) (eq? (variable-scope v) s))
      (raise-syntax-error
       'define-field
       (format "~a is not a constructor argument or a definition in the body" (syntax-e id))
       id))
    (set-variable-field! v (field reader writer)))

  (define (within s context)
    (cons (cons s context) (syntax-parameter-value #'contexts)))

  (define (defining scope-id index)
    (define s (scope-of scope-id))
    (within s (definition-ref s index)))

  (define ((deferring scope-id index refuse) stx)
    (define (refused e)
      (set-definition-failure! (definition-ref (scope-of scope-id) index) e)
      #'(void))
    (with-handlers ([exn:fail:syntax? refused])
      (refuse stx)))

  (define (make-code scope-id name)
    (code (scope-of scope-id) name '()))

  (define (running-on code-id self functions)
    (define c (syntax-local-value code-id))
    (within (code-scope c) (running c self functions)))

  (define (context-in s)
    (match (assq s (syntax-parameter-value #'contexts))
      [(cons _ context) context]
      [#f (constructor-code s)]))

  (define (captured-index! v user)
    (define s (variable-scope v))
    (define captured (scope-captured s))
    (cond
      [(index-of (map car captured) v eq?)]
      [(scope-sealed? s)
       (raise-syntax-error (scope-definer s) "used after the instance was built" (variable-id v))]
      [else
       (set-scope-captured! s (append captured (list (cons v user))))
       (length captured)]))

  (define (function-index! v c)
    (define functions (code-functions c))
    (or (index-of functions v eq?)
        (begin (set-code-functions! c (append functions (list v)))
               (length functions))))

  (define (reference v)
    (define s (variable-scope v))
    (match (context-in s)
      [(? definition? d)
       (set-definition-uses! d (cons v (definition-uses d)))
       (variable-id v)]
      [(running c self functions)
       (cond
         [(variable-field v) => (lambda (f) #`(#,(field-reader f) #,self))]
         [(variable-source v)
          #`(vector-ref #,functions #,(function-index! v c))]
         [else
          #`(vector-ref (#,(scope-captured-of s) #,self) #,(captured-index! v (code-name c)))])]))

  (define (assignment v stx id value)
    (define s (variable-scope v))
    (match (context-in s)
      [(running c self _)
       (match (variable-field v)
         [(field reader writer)
          #`(write-field! '#,(scope-owner s) #,self '#,(variable-name v)
                          #,reader #,writer #,value)]
         [#f
          (raise-syntax-error
           (code-name c)
           (format "cannot set! the constructor variable ~a; declare it with define-field"
                   (syntax-e id))
           stx id)])]
      [_
       (when (variable-source v)
         (raise-syntax-error
          (scope-definer s)
          (format "cannot set! ~a, a function defined in the body" (syntax-e id)) stx id))
       #`(set! #,(variable-id v)
               (syntax-parameterize ([contexts (defining (quote-syntax #,(scope-id s))
                                                 #,(definition-index (variable-definition v)))])
                 #,value))]))

  (define (uses-through-functions d)
    (let loop ([pending (definition-uses d)] [functions '()] [found '()])
      (match pending
        ['() (remove-duplicates (reverse found) eq?)]
        [(cons (? variable-source v) more)
         (if (memq v functions)
             (loop more functions found)
             (loop (append (definition-uses (variable-definition v)) more)
                   (cons v functions)
                   found))]
        [(cons v more) (loop more functions (cons v found))])))

  (define (uses-graph starts)
    (define (uses v) (uses-through-functions (variable-definition v)))
    (define nodes
      (let loop ([pending starts] [nodes '()])
        (match pending
          ['() (reverse nodes)]
          [(cons v more)
           (if (memq v nodes)
               (loop more nodes)
               (loop (append more (uses v)) (cons v nodes)))])))
    (values nodes
            (for/list ([v (in-list nodes)])
              (cons (variable-name v)
                    (for/list ([used (in-list (uses v))]) (index-of nodes used eq?))))))

  (define (refused-function s)
    (define run-by-constructor
      (for/list ([d (in-hash-values (scope-definitions s))] #:unless (definition-function? d)) d))
    (let loop ([pending run-by-constructor] [seen '()])
      (match pending
        ['() #f]
        [(cons d more)
         (cond
           [(definition-failure d)]
           [(memq d seen) (loop more seen)]
           [else
            (loop (append (map variable-definition (filter variable-source (definition-uses d)))
                          more)
                  (cons d seen))])])))

  (define (sealed! s)
    (set-scope-sealed?! s #t)))
