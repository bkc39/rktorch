#lang racket/base

(require (for-template racket/base
                       (only-in racket/contract/base -> any contract)
                       (only-in "constructor-body.rkt" constructor-body on-instance)
                       (only-in "field-walk.rkt" rebuilt-layer)
                       (only-in "layer-core.rkt" prop:rebuilder registry registry-forward)
                       (only-in "layer-fields.rkt"
                                assemble check-entry-arity entry-procedure no-forward
                                nothing-exempt?))
         (only-in racket/match match-define)
         (only-in racket/syntax format-id generate-temporary)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" contract-export entry-formals))

(provide instance-definition
         (struct-out accessors)
         (struct-out code-body)
         (struct-out region))

(struct region (form context read-only))

(struct code-body (key who region hidden-inputs formals body))

(struct accessors (read write! kept methods))

(define (entry-of code region-id makers)
  (match-define (code-body _ who-id _ hidden formals body) code)
  (syntax-parse #`(#,who-id #,formals . #,body)
    [(who:id (~var f (entry-formals "entry")) body:expr ...+)
     #:with ([checked ctc] ...)
     (for/list ([id (in-list (attribute f.id))] [c (in-list (attribute f.ctc))] #:when c)
       (list id c))
     #:with (checker ...) (generate-temporaries #'(checked ...))
     #:with procedure
     (syntax-property
      #'(lambda (f.id ... f.kw-decl ... . (~? f.restarg ()))
          (let ([checked (checker checked)] ...) body ...))
      'inferred-name (syntax-e #'who))
     (list
      #'((define checker
           (contract (-> ctc any) values 'who 'caller 'who (quote-syntax who)))
         ...)
      #`(entry-procedure
         (lambda (self kws kw-args inputs)
           (check-entry-arity 'who #,(length (attribute f.id)) #,(and (attribute f.restarg) #t)
                              #,hidden inputs)
           (on-instance #,region-id self #,makers #,(if (zero? hidden) #'#f #'(car inputs))
                        (keyword-apply procedure kws kw-args inputs)))))]))

(define (region-spec code)
  (match-define (region form context read-only) (code-body-region code))
  #`(#,form #,context #,read-only))

(define (instance-definition stx
                             #:definer definer
                             #:name name-id
                             #:arguments arguments
                             #:formals formals
                             #:contract contract
                             #:predicate predicate
                             #:definitions definitions
                             #:fields fields
                             #:assigned-later [assigned-later '()]
                             #:forward forward
                             #:methods [methods '()]
                             #:later-context [later-context #'#f]
                             #:exempt [exempt? #'nothing-exempt?]
                             #:kept [kept '()]
                             #:properties [properties (lambda (_a) #'())]
                             #:extra-methods [extra-methods (lambda (_a) #'())]
                             #:check [check (lambda (_field-values) #'(void))])
  (define bodies (if forward (cons forward methods) methods))
  (define (later? id) (and (memq (syntax-e id) assigned-later) #t))
  (syntax-parse (list name-id arguments definitions fields)
    [(name:id (argument:id ...) (definition ...) (field:id ...))
     #:with name? (format-id #'name "~a?" #'name)
     #:with (field-name ...) (map (lambda (f) (symbol->string (syntax-e f))) fields)
     #:with (later-field ...) (map later? fields)
     #:with sid (generate-temporary #'name)
     #:with sid? (format-id #'sid "~a?" #'sid)
     #:with (slot ...) (generate-temporaries fields)
     #:with ([kept-key kept-value] ...) kept
     #:with (kept-slot ...) (generate-temporaries #'(kept-key ...))
     #:with (captured names table) (generate-temporaries '(captured names methods))
     #:do [(define (reader slot) (format-id #'sid "~a-~a" #'sid slot))
           (define (writer slot) (format-id #'sid "set-~a-~a!" #'sid slot))
           (define (keyed keys ids)
             (define table
               (for/hasheq ([k (in-list keys)] [id (in-list ids)]) (values (syntax-e k) id)))
             (lambda (key) (hash-ref table key)))]
     #:with (read ...) (map reader (attribute slot))
     #:with (write! ...) (map writer (attribute slot))
     #:with (kept-ref ...) (map reader (attribute kept-slot))
     #:with captured-ref (reader #'captured)
     #:with names-of (reader #'names)
     #:with methods-of (reader #'table)
     #:with set-captured! (writer #'captured)
     #:do [(define access
             (accessors (keyed fields (attribute read)) (keyed fields (attribute write!))
                        (keyed (attribute kept-key) (attribute kept-ref)) #'methods-of))]
     #:with (property ...) (properties access)
     #:with ([extra-method-key extra-method] ...) (extra-methods access)
     #:with (region ...) (generate-temporaries (map code-body-who bodies))
     #:with (makers ...) (generate-temporaries (map code-body-who bodies))
     #:with (spec ...) (map region-spec bodies)
     #:with (((checker-def ...) proc) ...)
     (map entry-of bodies (attribute region) (attribute makers))
     #:with (key ...) (map code-body-key methods)
     #:with (made ...) (generate-temporaries #'(key ...))
     #:with (made-forward ...) (if forward (list (generate-temporary 'forward)) '())
     #:with checked (check (attribute slot))
     #:with export (contract-export stx #'name #'name? contract predicate)
     #`(begin
         (struct sid registry ([slot #:mutable] ... [captured #:mutable] names table kept-slot ...)
           #:reflection-name 'name
           #:property prop:rebuilder
           (lambda (self child tensor seen) (rebuild self child tensor seen))
           property ...)
         (define name? sid?)
         checker-def ... ...
         (define (rebuild self child tensor seen)
           (rebuilt-layer
            self
            #:memo seen #:child child #:tensor tensor #:who 'name
            #:make (lambda (forward params buffers children mode slot ...)
                     (sid forward params buffers children mode slot ...
                          (vector) (names-of self) (methods-of self) (kept-ref self) ...))
            #:forward (registry-forward self)
            #:names '(field-name ...)
            #:values (list (read self) ...)
            #:fill (lambda (copy slot ...) (write! copy slot) ... (void))
            #:captured-names (names-of self)
            #:captured (captured-ref self)
            #:recapture set-captured!))
         (define (name . #,formals)
           (let ([kept-slot kept-value] ...)
             (constructor-body
              #:definer #,definer
              #:owner name
              #:arguments (argument ...)
              #:fields ([field read write! later-field] ...)
              #:captured captured-ref
              #:later-context #,later-context
              #:later-bodies ([region makers spec proc] ...)
              #:exempt #,exempt?
              #:build (lambda (names captured made-forward ... made ... slot ...)
                        checked
                        (define methods (hasheq (~@ 'key made) ...
                                                (~@ 'extra-method-key extra-method) ...))
                        (define (make forward params buffers children mode slot ...)
                          (sid forward params buffers children mode slot ...
                               captured names methods kept-slot ...))
                        (assemble 'name make
                                  #,(if forward (car (attribute made-forward)) #'(no-forward 'name))
                                  'train '(field-name ...) (list slot ...)))
              definition ...)))
         export)]))
