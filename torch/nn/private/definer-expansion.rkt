#lang racket/base

(require (for-template racket/base
                       (only-in "constructor-body.rkt" constructor-body on-instance)
                       (only-in "field-walk.rkt" rebuilt-layer)
                       (only-in "layer-core.rkt" prop:rebuilder registry registry-forward)
                       (only-in "layer-fields.rkt" assemble no-forward nothing-exempt?))
         (only-in racket/match match-define)
         (only-in racket/syntax format-id generate-temporary)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" contract-export)
         (only-in "entry-syntax.rkt" entry))

(provide instance-definition
         (struct-out accessors)
         (struct-out code-body))

;; region: the syntax (name context read-only), make-region's arguments.
;; hidden: how many leading inputs the caller supplies; the first is context's argument.
(struct code-body (key who region hidden formals body))

(struct accessors (read write! kept methods))

(define (entries bodies regions makers)
  (for/list ([b (in-list bodies)] [region (in-list regions)] [makers (in-list makers)])
    (match-define (code-body _ who _ hidden formals body) b)
    (define (in-scope self inputs body)
      #`(on-instance #,region #,self #,makers #,(if (zero? hidden) #'#f #`(car #,inputs)) #,body))
    (syntax-parse #`(#,hidden #,who #,formals . #,body)
      [(~var e (entry in-scope)) (list #'(e.checker-def ...) #'e.proc)])))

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
     #:with (spec ...) (map code-body-region bodies)
     #:with (((checker-def ...) proc) ...)
     (entries bodies (attribute region) (attribute makers))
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
