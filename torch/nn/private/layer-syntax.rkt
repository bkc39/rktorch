#lang racket/base

(require (for-template racket/base
                       (only-in "body-forms.rkt" define-forward define-on-move)
                       (only-in "constructor-body.rkt" constructor-body on-instance)
                       (only-in "field-walk.rkt" rebuilt-layer)
                       (only-in "layer-core.rkt"
                                prop:on-move prop:rebuilder registry registry-forward)
                       (only-in "layer-fields.rkt" assemble))
         (only-in racket/list append-map)
         (only-in racket/syntax format-id generate-temporary)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" contract-export entry-formals)
         (only-in "definer-forms.rkt"
                  body-form body-form-definitions body-form-fields body-form-kind
                  body-form-stx check-body-forms check-options-first constructor-form
                  constructor-header definer-options)
         (only-in "entry-syntax.rkt" entry))

(provide layer-definition)

(define (layer-form form arguments)
  (syntax-parse form
    #:literals (define-forward define-on-move)
    [(define-forward ~! (~var _ (entry-formals "forward")) _:expr ...+)
     (body-form 'define-forward '() '() form)]
    [(define-on-move ~! _:expr ...+)
     (body-form 'define-on-move '() '() form)]
    [_ (constructor-form form arguments)]))

(define (form-of kind forms)
  (for/first ([form (in-list forms)] #:when (eq? (body-form-kind form) kind))
    (body-form-stx form)))

(define (check-header stx)
  (syntax-parse stx
    [(_ (_:id . _) . _) (void)]
    [(_ (~optional header) . _)
     (raise-syntax-error
      #f "expected a constructor header, (name argument ...)" stx (attribute header))]))

(define (moved-method form)
  (syntax-parse form
    [(_ body ...+)
     #'([moved moved-functions define-on-move
         (lambda (self) (on-instance moved self moved-functions (let () body ...)))])]
    [_ #f]))

(define (accessors sid slots)
  (for/list ([slot (in-list slots)])
    (format-id sid "~a-~a" sid slot)))

(define (mutators sid slots)
  (for/list ([slot (in-list slots)])
    (format-id sid "set-~a-~a!" sid slot)))

(define (layer-definition stx)
  (check-header stx)
  (syntax-parse stx
    [(_ header:constructor-header option:definer-options form ...)
     #:do [(check-options-first stx (attribute form) '(#:contract #:predicate))
           (define forms
             (for/list ([form (in-list (attribute form))])
               (layer-form form (attribute header.id))))
           (check-body-forms stx forms #:required '(define-forward))]
     #:with name #'header.name
     #:with name? (format-id #'name "~a?" #'name)
     #:with (field ...) (append-map body-form-fields forms)
     #:with (field-name ...) (for/list ([field (in-list (attribute field))])
                               (symbol->string (syntax-e field)))
     #:with sid (generate-temporary #'name)
     #:with sid? (format-id #'sid "~a?" #'sid)
     #:with (slot ...) (generate-temporaries #'(field ...))
     #:with (captured names methods) (generate-temporaries '(captured names methods))
     #:with (read ...) (accessors #'sid (attribute slot))
     #:with (write! ...) (mutators #'sid (attribute slot))
     #:with (captured-of names-of methods-of) (accessors #'sid (list #'captured #'names #'methods))
     #:with (set-captured!) (mutators #'sid (list #'captured))
     #:with (forward-code forward-functions) (generate-temporaries '(forward functions))
     #:with (~var fe (entry (lambda (self body)
                              #`(on-instance forward-code #,self forward-functions #,body))))
     (syntax-parse (form-of 'define-forward forms)
       [(_ formals . body) #'(0 name formals . body)])
     #:with (method ...) (or (moved-method (form-of 'define-on-move forms)) #'())
     #:with (moved-property ...)
     (if (null? (attribute method))
         #'()
         #'(#:property prop:on-move
            (lambda (self) ((hash-ref (methods-of self) 'define-on-move) self))))
     #:with ([_ _ method-name _] ...) #'(method ...)
     #:with (made ...) (generate-temporaries #'(method ...))
     #:with (definition ...) (append-map body-form-definitions forms)
     #:with export (contract-export stx #'name #'name? (attribute option.ctc)
                                    (attribute option.pred))
     #'(begin
         (struct sid registry ([slot #:mutable] ... [captured #:mutable] names methods)
           #:reflection-name 'name
           #:property prop:rebuilder
           (lambda (self child tensor seen) (rebuild self child tensor seen))
           moved-property ...)
         (define name? sid?)
         fe.checker-def ...
         (define (rebuild self child tensor seen)
           (rebuilt-layer
            self
            #:memo seen #:child child #:tensor tensor #:who 'name
            #:make (lambda (forward params buffers children mode slot ...)
                     (sid forward params buffers children mode slot ...
                          (vector) (names-of self) (methods-of self)))
            #:forward (registry-forward self)
            #:names '(field-name ...)
            #:values (list (read self) ...)
            #:fill (lambda (copy slot ...) (write! copy slot) ... (void))
            #:captured-names (names-of self)
            #:captured (captured-of self)
            #:recapture set-captured!))
         (define (name . header.formals)
           (constructor-body
            #:definer define-layer
            #:owner name
            #:arguments (header.id ...)
            #:fields ([field read write!] ...)
            #:captured captured-of
            #:codes ([forward-code forward-functions define-forward fe.proc] method ...)
            #:build (lambda (names captured forward made ... slot ...)
                      (define methods (hasheq (~@ 'method-name made) ...))
                      (define (make forward params buffers children mode slot ...)
                        (sid forward params buffers children mode slot ...
                             captured names methods))
                      (assemble 'name make forward 'train '(field-name ...) (list slot ...)))
            definition ...))
         export)]))
