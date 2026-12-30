#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list check-duplicates)
                     (only-in racket/match match)
                     (only-in racket/syntax format-id generate-temporary)
                     ;; whole-module on purpose: the expansion needs bindings
                     ;; only-in would strip
                     syntax/parse/pre
                     (only-in "../private/definer.rkt"
                              exported-predicate field-of forward-formal forward-keyword
                              init-formals layer-fields)
                     (only-in "private/trainer-syntax.rkt"
                              callback-definition hook-header hook-params reader-form
                              step-formals trainer-definition trainer-options))
         (only-in racket/contract/base -> any/c contract-out)
         (only-in (submod "../nn/layer.rkt" private) define-layer*)
         (only-in "../nn/private/body-forms.rkt" define-field define-field* define-forward)
         (only-in "private/checks.rkt"
                  captured-arguments checked-best-checkpoint checked-hparams!
                  checked-last-checkpoints checked-state-key configured-callbacks
                  configured-optimizers readable-arguments training-step-result)
         ;; whole-module on purpose: all-from-out re-exports the import
         "private/trainer-forms.rkt"
         (only-in (submod "private/trainer-forms.rkt" expansion)
                  callback-reader hook-log! with-hook-context)
         (only-in "private/types.rkt"
                  callback-property callback? method-of prop:callback prop:trainer trainer-info
                  trainer?))

(provide (all-from-out "private/trainer-forms.rkt")
         define-callback
         define-field
         define-field*
         define-forward
         define-trainer
         (contract-out [callback? (-> any/c boolean?)]
                       [trainer? (-> any/c boolean?)]))

(module+ private
  (provide (for-syntax hook-log!)))

(begin-for-syntax
  (define ((read-only-field who message value) stx)
    (syntax-parse stx
      [((~literal set!) field:id . _) (raise-syntax-error who message stx #'field)]
      [(_ arg ...) #`(#,value arg ...)]
      [_:id value])))

(define-syntax (with-read-only-fields stx)
  (syntax-parse stx
    [(_ who:id message:str (field:id ...) body:expr ...+)
     #:with (value ...) (generate-temporaries #'(field ...))
     #'(let ([value field] ...)
         (let-syntax ([field (make-set!-transformer
                              (read-only-field 'who message (quote-syntax value)))]
                      ...)
           body ...))]))

(begin-for-syntax
  (define-syntax-class forward-formals
    #:description "forward formals"
    (pattern ((~alt _:forward-formal _:forward-keyword) ... . (~or* () _:id))))

  (define-syntax-class offer-head
    #:description "define-last-checkpoints or define-best-checkpoint"
    #:attributes (kind check keyword)
    (pattern (~literal define-last-checkpoints)
      #:attr kind 'define-last-checkpoints
      #:with check #'checked-last-checkpoints
      #:with keyword #'#:last-offer)
    (pattern (~literal define-best-checkpoint)
      #:attr kind 'define-best-checkpoint
      #:with check #'checked-best-checkpoint
      #:with keyword #'#:best-offer))

  (define (offer-parts form)
    (syntax-parse form
      [(who:offer-head body:expr ...+)
       #`(#,(generate-temporary #'who) who.check who.keyword who body ...)]))

  (define (method r name formals body)
    #`(#:method #:hidden-arguments 1 (#,name #,r . #,formals)
       (with-hook-context #,name #,r #,@body)))

  (define-syntax-class (any-body-form automatic?)
    #:description #f
    #:attributes (kind owner (clause 1))
    (pattern ((~literal define-init) :init-formals _:expr ...+)
      #:attr kind 'define-init
      #:attr owner 'both
      #:with (clause ...) #'())
    (pattern ((~literal define-forward) formals:forward-formals body:expr ...+)
      #:attr kind 'define-forward
      #:attr owner 'trainer
      #:with (clause ...) #'(#:forward formals body ...))
    (pattern ((~literal define-optimizers) body:expr ...+)
      #:attr kind 'define-optimizers
      #:attr owner 'trainer
      #:with (clause ...)
      (method (generate-temporary 'run) #'configure-optimizers #'()
              #`((configured-optimizers #,automatic?
                                        (call-with-values (lambda () body ...) list)))))
    (pattern ((~literal define-callbacks) body:expr ...+)
      #:attr kind 'define-callbacks
      #:attr owner 'trainer
      #:with (clause ...)
      (method (generate-temporary 'run) #'configure-callbacks #'()
              #'((configured-callbacks (call-with-values (lambda () body ...) list)))))
    (pattern ((~literal define-hparams) _:id ...+)
      #:attr kind 'define-hparams
      #:attr owner 'trainer
      #:with (clause ...) #'())
    (pattern ((~literal define-training-step) formals:step-formals body:expr ...+)
      #:attr kind 'define-training-step
      #:attr owner 'trainer
      #:with (clause ...)
      (method (generate-temporary 'run) #'training-step #'formals
              #'((call-with-values (lambda () body ...)
                                   (lambda results (training-step-result results))))))
    (pattern ((~literal define-validation-step) formals:step-formals body:expr ...+)
      #:attr kind 'define-validation-step
      #:attr owner 'trainer
      #:with (clause ...)
      (method (generate-temporary 'run) #'validation-step #'formals #'(body ...)))
    (pattern ((~literal define-test-step) formals:step-formals body:expr ...+)
      #:attr kind 'define-test-step
      #:attr owner 'trainer
      #:with (clause ...) (method (generate-temporary 'run) #'test-step #'formals #'(body ...)))
    (pattern ((~literal define-predict-step) formals:step-formals body:expr ...+)
      #:attr kind 'define-predict-step
      #:attr owner 'trainer
      #:with (clause ...)
      (method (generate-temporary 'run) #'predict-step #'formals #'(body ...)))
    (pattern ((~literal define-hook) (hook:id . formals:hook-params) body:expr ...+)
      #:attr kind 'define-hook
      #:attr owner 'both
      #:with (clause ...) (method (generate-temporary 'run) #'hook #'formals #'(body ...)))
    (pattern ((~literal define-state-key) key:expr)
      #:attr kind 'define-state-key
      #:attr owner 'callback
      #:with (clause ...) #'(#:method (state-key) (checked-state-key key)))
    (pattern ((~literal define-reader) . _)
      #:attr kind 'define-reader
      #:attr owner 'callback
      #:with (clause ...) #'()))

  (define (reader-definitions stx name domain field-ids reader-forms)
    (syntax-parse #`(#,@reader-forms)
      #:context (list 'define-reader stx)
      [(r:reader-form ...)
       #:do [(define twice (check-duplicates (attribute r.id) eq? #:key syntax-e))]
       #:fail-when twice (format "~a is defined twice" (syntax-e twice))
       #:with (reader ...) (for/list ([id (in-list (attribute r.id))])
                             (format-id name "~a-~a" name id #:source id))
       #:with (key ...) (generate-temporaries #'(r.id ...))
       #`(((~@ #:method (key)
               (with-read-only-fields define-reader "a reader cannot set! a field" (#,@field-ids)
                 r.body ...))
           ...)
          ((define reader (callback-reader 'reader '#,domain #,domain (method-of 'key))) ...
           (~? (provide (contract-out [reader (-> #,domain r.ctc)]))) ...))]))

  (define (forms-of kind forms kinds)
    (for/list ([f (in-list forms)] [k (in-list kinds)] #:when (eq? k kind)) f))

  (define (owner-problem kind owner side)
    (and (not (memq owner (list side 'both)))
         (format "~a is a define-~a form" kind owner)))

  (define-syntax-class (body-form side automatic?)
    #:description "a define-trainer or define-callback body form"
    #:attributes (kind offer (clause 1))
    (pattern (~var form (any-body-form automatic?))
      #:do [(define problem (owner-problem (attribute form.kind) (attribute form.owner) side))]
      #:fail-when problem problem
      #:attr kind (attribute form.kind)
      #:attr offer #f
      #:with (clause ...) #'(form.clause ...))
    (pattern (head:offer-head . _)
      #:do [(define problem (owner-problem (attribute head.kind) 'callback side))]
      #:fail-when problem problem
      #:attr kind (attribute head.kind)
      #:attr offer this-syntax
      #:with (clause ...) #'()))

  (define (capture args shapes ids)
    #`(set! #,args (let ([given (captured-arguments '#,shapes (list #,@ids))])
                     (lambda () given))))

  (define (init-clauses init-form args field-decls #:check check)
    (syntax-parse (or init-form #`(define-init #,@field-decls))
      [(_ formals:init-formals body ...)
       #`(#:init formals #,(capture args (attribute formals.shapes) (attribute formals.id))
          body ... #,check)]))

  (define (callback-init-clauses init-form)
    (syntax-parse (or init-form #'(_))
      [(_ formals body ...) #'(#:init formals body ...)]
      [(_) #'()]))

  (define ((definer who side) stx)
    (syntax-parse stx
      [(_ name:id fields (~var opt (trainer-options side))
          (~var form (body-form side (attribute opt.automatic?))) ...)
       #:do [(define forms (attribute form))
             (define kinds (attribute form.kind))
             (define repeated (check-duplicates (remq* '(define-hook define-reader) kinds)))
             (define kind (attribute opt.kind))]
       #:fail-when repeated (format "~a appears twice" repeated)
       #:do [(define offers (filter values (attribute form.offer)))
             (define kindless (and (not (eq? kind 'checkpoint)) (pair? offers) (car offers)))]
       #:fail-when kindless
       (format "~a needs #:kind checkpoint" (syntax-e (car (syntax-e kindless))))
       #:with ((offer-key offer-check offer-keyword offer-who offer-body ...) ...)
       (map offer-parts offers)
       #:with (~var f (layer-fields (and (memq 'define-init kinds) "define-init"))) #'fields
       #:with domain (if (attribute opt.ctc)
                         (exported-predicate #'name (attribute opt.pred))
                         (format-id #'name "~a?" #'name))
       #:with ((reader-clause ...) (reader-definition ...))
       (reader-definitions stx #'name #'domain (attribute f.id)
                           (forms-of 'define-reader forms kinds))
       #:do [(syntax-parse #`(#,@(forms-of 'define-hook forms kinds))
               #:context (list 'define-hook stx)
               [((_ (~var header (hook-header side)) . _) ...)
                #:do [(define twice
                        (check-duplicates (attribute header.id) eq? #:key syntax-e))]
                #:fail-when twice (format "~a is defined twice" (syntax-e twice))
                (void)])
             (define field-names (map syntax-e (attribute f.id)))
             (define hparams
               (syntax-parse #`(#,@(forms-of 'define-hparams forms kinds))
                 #:context (list 'define-hparams stx)
                 [((_ (~var h (field-of field-names (syntax-e #'name))) ...) ...)
                  (apply append (attribute h))]))
             (define init-form (findf values (forms-of 'define-init forms kinds)))
             (define automatic? (attribute opt.automatic?))]
       #:with (hparam ...) hparams
       #:with (args key value) (generate-temporaries '(arguments name value))
       #:with check-hparams #'(checked-hparams! 'name '(hparam ...) (list hparam ...))
       (match side
         ['trainer
          #`(define-layer* name (f.id ... args)
              #,@(init-clauses init-form #'args #'(((~@ f.decl ...) ...)) #:check #'check-hparams)
              (~? (~@ #:contract opt.ctc))
              (~? (~@ #:predicate opt.pred))
              #:property prop:trainer (trainer-info '#,kinds #,automatic? '(hparam ...))
              #:method (hyperparameters)
              (hash-set* (readable-arguments (args)) (~@ 'hparam hparam) ...)
              #:method (init-arguments)
              (args)
              #:method (set-hyperparameter! key value)
              (case key
                [(hparam) (set! hparam value)] ...)
              form.clause ... ...)]
         ['callback
          #`(begin
              (define-layer* name fields
                #,@(callback-init-clauses init-form)
                (~? (~@ #:contract opt.ctc))
                (~? (~@ #:predicate opt.pred))
                #:property prop:callback
                (callback-property '#,kind (gensym 'name) #:name 'name
                                   (~@ offer-keyword (method-of 'offer-key)) ...)
                #,@(if (memq 'define-state-key kinds)
                       #'()
                       #'(#:method (state-key) (symbol->string 'name)))
                (~@ #:method (offer-key)
                    (offer-check
                     (with-read-only-fields offer-who "the body cannot set! a field" (f.id ...)
                       offer-body ...)))
                ...
                reader-clause ...
                form.clause ... ...)
              reader-definition ...)])])))

(define-syntax (define-trainer stx)
  (syntax-parse stx
    [(_ (~not _:id) . _) (trainer-definition stx)]
    [_ ((definer 'define-trainer 'trainer) stx)]))

(define-syntax (define-callback stx)
  (syntax-parse stx
    [(_ (~not _:id) . _) (callback-definition stx)]
    [_ ((definer 'define-callback 'callback) stx)]))
