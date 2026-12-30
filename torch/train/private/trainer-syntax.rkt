#lang racket/base

(require (for-template racket/base
                       (only-in racket/contract/base -> contract-out)
                       (only-in "../../nn/private/body-forms.rkt" define-forward define-on-move)
                       (only-in "../../nn/private/layer-fields.rkt"
                                prop:layer-methods write-field!)
                       (only-in "checks.rkt"
                                captured-arguments checked-best-checkpoint checked-hparams!
                                checked-last-checkpoints checked-state-key configured-callbacks
                                configured-optimizers readable-arguments training-step-result)
                       "trainer-forms.rkt"
                       (only-in (submod "trainer-forms.rkt" expansion)
                                callback-reader with-any-hook-context with-hook-context)
                       (only-in "types.rkt"
                                callback-property callback? method-of prop:callback prop:trainer
                                trainer-info))
         (only-in racket/list append* append-map check-duplicates)
         (only-in racket/match match)
         (only-in racket/syntax format-id generate-temporary)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in "../../nn/private/definer-expansion.rkt"
                  accessors-kept accessors-methods accessors-read accessors-write! code-body
                  code-body-key code-body? instance-definition)
         (only-in "../../nn/private/definer-forms.rkt"
                  check-body-forms check-options-first constructor-form-definitions
                  constructor-form? constructor-header declared-fields later-body
                  later-body-contents later-body-kind later-body-stx later-body?
                  parse-constructor-form)
         (only-in "../../private/definer.rkt"
                  contract-placement-problem entry-formals exported-predicate forward-formal)
         (only-in "hooks.rkt" hook-arity-problem hook-for-side))

(provide callback-definition
         definer-options
         hook-header
         hook-params
         reader-form
         step-formals
         trainer-definition)

(define-syntax-class callback-kind
  #:description "callback kind (plain, monitor or checkpoint)"
  #:opaque
  (pattern (~or* (~datum plain) (~datum monitor) (~datum checkpoint))))

(define-splicing-syntax-class (definer-options side) ;; noqa
  #:attributes (ctc pred automatic? kind)
  (pattern (~seq (~alt (~optional (~seq #:contract ~! ctc:expr))
                       (~optional (~seq #:predicate ~! pred:id))
                       (~optional (~seq #:automatic-optimization? ~!
                                        (~fail #:when (eq? side 'callback)
                                               "#:automatic-optimization? is a define-trainer option")
                                        automatic:boolean))
                       (~optional (~seq #:kind ~!
                                        (~fail #:when (eq? side 'trainer)
                                               "#:kind is a define-callback option")
                                        kind-name:callback-kind)))
                 ...)
    #:attr automatic? (if (attribute automatic) (syntax-e #'automatic) #t)
    #:attr kind (if (attribute kind-name) (syntax-e #'kind-name) 'plain)))

(define-syntax-class step-formals
  #:description "step formals: (input ...) or (input ... . rest-id)"
  (pattern (_:forward-formal ... . (~or* () _:id))))

(define-syntax-class hook-params
  #:description "hook formals: (id ...) or (id ... . rest-id)"
  #:attributes (count rest?)
  (pattern (x:id ... . (~or* () r:id))
    #:attr count (length (attribute x))
    #:attr rest? (and (attribute r) #t)))

(define-syntax-class (hook-name side)
  #:attributes (hook)
  (pattern id:id
    #:do [(define-values (h problem) (hook-for-side (syntax-e #'id) side))]
    #:fail-when problem problem
    #:attr hook h))

(define-syntax-class (hook-header side) ;; noqa
  #:attributes (id formals)
  (pattern ((~var id (hook-name side)) . formals:hook-params)
    #:do [(define problem (hook-arity-problem (attribute id.hook)
                                              (attribute formals.count)
                                              (attribute formals.rest?)))]
    #:fail-when (and problem #'id) problem))

(define-syntax-class reader-header
  #:description #f
  #:attributes (id)
  (pattern (id:id))
  (pattern (~and header (~not (_:id)))
    #:fail-when #'header "a reader takes only the callback; expected (reader-id)"
    #:with id #'header))

(define-syntax-class reader-form
  #:description "a define-reader form"
  #:attributes (id ctc (body 1))
  (pattern (_ header:reader-header (~optional (~seq #:contract ctc:expr)) body:expr ...+)
    #:do [(define problem (and (attribute ctc) (contract-placement-problem)))
          (when problem
            (raise-syntax-error #f problem this-syntax #'ctc))]
    #:with id #'header.id))

(struct reader code-body (id ctc))

(define (in-hook hook form formals body)
  (code-body hook hook #`(#,form (with-hook-context #,hook) #f)
             1 #`(#,(generate-temporary 'run) . #,formals) body))

(define (read-only key form body)
  (code-body key form #`(#,form #f "the body") 0 #'() body))

(define (reading form)
  (syntax-parse form
    #:context (list 'define-reader form)
    [r:reader-form
     (reader (generate-temporary #'r.id) #'define-reader #'(define-reader #f "a reader")
             0 #'() #'(r.body ...) #'r.id (attribute r.ctc))]))

(define ((trainer-body name automatic?) form)
  (define (step hook kind)
    (syntax-parse form
      [(_ formals:step-formals body:expr ...+) (in-hook hook kind #'formals #'(body ...))]))
  (syntax-parse form
    #:literals (define-forward define-optimizers define-callbacks define-hparams
                 define-training-step define-validation-step define-test-step
                 define-predict-step)
    [(define-forward ~! (~and formals (~var _ (entry-formals "forward"))) body:expr ...+)
     (code-body 'define-forward name #'(define-forward #f #f) 0 #'formals #'(body ...))]
    [(define-optimizers ~! body:expr ...+)
     (in-hook #'configure-optimizers #'define-optimizers #'()
              #`((configured-optimizers #,automatic?
                                        (call-with-values (lambda () body ...) list))))]
    [(define-callbacks ~! body:expr ...+)
     (in-hook #'configure-callbacks #'define-callbacks #'()
              #'((configured-callbacks (call-with-values (lambda () body ...) list))))]
    [(define-hparams ~! field:id ...+) (attribute field)]
    [(define-training-step ~! formals:step-formals body:expr ...+)
     (in-hook #'training-step #'define-training-step #'formals
              #'((call-with-values (lambda () body ...)
                                   (lambda results (training-step-result results)))))]
    [(define-validation-step . _) (step #'validation-step #'define-validation-step)]
    [(define-test-step . _) (step #'test-step #'define-test-step)]
    [(define-predict-step . _) (step #'predict-step #'define-predict-step)]))

(define (callback-body form)
  (syntax-parse form
    #:literals (define-state-key define-reader define-last-checkpoints define-best-checkpoint)
    [(define-state-key ~! key:expr)
     (read-only #'state-key #'define-state-key #'((checked-state-key key)))]
    [(define-last-checkpoints ~! body:expr ...+)
     (read-only #'last-checkpoints #'define-last-checkpoints
                #'((checked-last-checkpoints (let () body ...))))]
    [(define-best-checkpoint ~! body:expr ...+)
     (read-only #'best-checkpoint #'define-best-checkpoint
                #'((checked-best-checkpoint (let () body ...))))]
    [(define-reader . _) (reading form)]))

(define trainer-forms
  (syntax->list #'(define-forward define-optimizers define-callbacks define-hparams
                    define-training-step define-validation-step define-test-step
                    define-predict-step)))

(define callback-forms
  (syntax->list #'(define-state-key define-reader define-last-checkpoints
                    define-best-checkpoint)))

(define (form-named id forms)
  (define found (member id forms free-identifier=?))
  (and found (syntax-e (car found))))

(define (form-owners kind)
  (if (eq? kind 'define-forward) "define-layer or define-trainer" "define-trainer"))

(define ((parse-form side arguments parse-body) form)
  (define definer (if (eq? side 'trainer) 'define-trainer 'define-callback))
  (define (belongs-to kind owners)
    (raise-syntax-error definer (format "~a is a ~a form" kind owners) form))
  (syntax-parse form
    #:literals (define-hook define-init define-on-move)
    [(define-hook . _)
     (syntax-parse form
       #:context (list 'define-hook form)
       [(_ (~var header (hook-header side)) body:expr ...+)
        (later-body 'define-hook
                    (in-hook #'header.id #'define-hook #'header.formals #'(body ...)) form)])]
    [(define-on-move . _) (belongs-to 'define-on-move "define-layer")]
    [(define-init . _)
     (raise-syntax-error
      'define-init
      "the constructor's arguments go in the header and its code directly in the body" form)]
    [(head:id . _)
     (define trainer-kind (form-named #'head trainer-forms))
     (define callback-kind (form-named #'head callback-forms))
     (cond
       [(and trainer-kind (eq? side 'callback))
        (belongs-to trainer-kind (form-owners trainer-kind))]
       [(and callback-kind (eq? side 'trainer)) (belongs-to callback-kind "define-callback")]
       [(or trainer-kind callback-kind)
        => (lambda (kind) (later-body kind (parse-body form) form))]
       [else (parse-constructor-form form arguments)])]
    [_ (parse-constructor-form form arguments)]))

(define (contents-of kind forms)
  (for/list ([form (in-list forms)]
             #:when (and (later-body? form) (eq? (later-body-kind form) kind)))
    (later-body-contents form)))

(define (methods-of forms)
  (for/list ([form (in-list forms)]
             #:when (and (later-body? form) (not (eq? (later-body-kind form) 'define-forward)))
             [contents (in-value (later-body-contents form))]
             #:when (code-body? contents))
    contents))

(define (definitions-of forms)
  (append-map constructor-form-definitions (filter constructor-form? forms)))

(define (check-defined-once stx form ids)
  (define twice (check-duplicates ids eq? #:key syntax-e))
  (when twice
    (raise-syntax-error form (format "~a is defined twice" (syntax-e twice)) stx twice)))

(define (check-hooks stx forms)
  (check-defined-once stx 'define-hook (map code-body-key (contents-of 'define-hook forms))))

(define (hparams-of stx name forms fields)
  (define declared (map syntax-e fields))
  (for/list ([id (in-list (append* (contents-of 'define-hparams forms)))])
    (define hparam (syntax-e id))
    (unless (memq hparam declared)
      (raise-syntax-error
       'define-hparams
       (format "~a is not a field of ~a; declare it with define-field" hparam (syntax-e name))
       stx id))
    hparam))

(define (stored-methods access)
  #`(#:property prop:layer-methods (lambda (self) (#,(accessors-methods access) self))))

(define (trainer-definition stx)
  (syntax-parse stx
    [(_ header:constructor-header (~var option (definer-options 'trainer)) form ...)
     #:do [(check-options-first stx (attribute form)
                                '(#:contract #:predicate #:automatic-optimization?))
           (define automatic? (attribute option.automatic?))
           (define forms
             (map (parse-form 'trainer (attribute header.id)
                              (trainer-body #'header.name automatic?))
                  (attribute form)))
           (check-body-forms stx forms #:repeatable '(define-hook))
           (check-hooks stx forms)
           (define fields (declared-fields forms))
           (define hparams (hparams-of stx #'header.name forms fields))]
     #:with name #'header.name
     #:with (hparam ...) hparams
     #:with (body-kind ...) (map later-body-kind (filter later-body? forms))
     (instance-definition
      stx
      #:definer #'define-trainer
      #:name #'name
      #:arguments (attribute header.id)
      #:formals #'header.formals
      #:contract (attribute option.ctc)
      #:predicate (attribute option.pred)
      #:definitions (definitions-of forms)
      #:fields fields
      #:assigned-later hparams
      #:forward (match (contents-of 'define-forward forms)
                  [(list forward) forward]
                  ['() #f])
      #:methods (methods-of forms)
      #:later-context #'(with-any-hook-context)
      #:exempt #'callback?
      #:kept #`([arguments (captured-arguments '#,(attribute header.shapes) (list header.id ...))])
      #:properties
      (lambda (access)
        #`(#,@(stored-methods access)
           #:property prop:trainer
           (trainer-info '(body-kind ...) #,automatic? '(hparam ...))))
      #:extra-methods
      (lambda (access)
        (with-syntax ([arguments-of ((accessors-kept access) 'arguments)]
                      [(read ...) (map (accessors-read access) hparams)]
                      [(write! ...) (map (accessors-write! access) hparams)])
          #'([hyperparameters
              (lambda (self)
                (hash-set* (readable-arguments (arguments-of self))
                           (~@ 'hparam (read self)) ...))]
             [init-arguments arguments-of]
             [set-hyperparameter!
              (lambda (self key value)
                (case key
                  [(hparam) (write-field! 'name self 'hparam read write! value)] ...))])))
      #:check
      (lambda (field-values)
        (define value-of
          (for/hasheq ([field (in-list fields)] [value (in-list field-values)])
            (values (syntax-e field) value)))
        #`(checked-hparams! 'name '(hparam ...)
                            (list #,@(for/list ([h (in-list hparams)]) (hash-ref value-of h))))))]))

(define (check-offers stx forms kind)
  (for ([form (in-list forms)]
        #:when (later-body? form)
        [offer (in-value (later-body-kind form))]
        #:when (memq offer '(define-last-checkpoints define-best-checkpoint))
        #:unless (eq? kind 'checkpoint))
    (raise-syntax-error #f (format "~a needs #:kind checkpoint" offer) stx (later-body-stx form))))

(define (offers-of forms)
  (define (offer kind keyword key)
    (if (null? (contents-of kind forms))
        #'()
        #`(#,keyword (method-of '#,key))))
  #`(#,@(offer 'define-last-checkpoints '#:last-offer 'last-checkpoints)
     #,@(offer 'define-best-checkpoint '#:best-offer 'best-checkpoint)))

(define (callback-definition stx)
  (syntax-parse stx
    [(_ header:constructor-header (~var option (definer-options 'callback)) form ...)
     #:do [(check-options-first stx (attribute form) '(#:contract #:predicate #:kind))
           (define forms
             (map (parse-form 'callback (attribute header.id) callback-body) (attribute form)))
           (check-body-forms stx forms #:repeatable '(define-hook define-reader))
           (check-hooks stx forms)
           (check-offers stx forms (attribute option.kind))
           (define readers (contents-of 'define-reader forms))
           (check-defined-once stx 'define-reader (map reader-id readers))]
     #:with name #'header.name
     #:with domain (if (attribute option.ctc)
                       (exported-predicate #'name (attribute option.pred))
                       (format-id #'name "~a?" #'name))
     #:with (reader-name ...) (for/list ([r (in-list readers)])
                                (define id (reader-id r))
                                (format-id #'name "~a-~a" #'name id #:source id))
     #:with (reader-key ...) (map code-body-key readers)
     #:with ([exported result/c] ...) (for/list ([id (in-list (attribute reader-name))]
                                                 [r (in-list readers)]
                                                 #:when (reader-ctc r))
                                        (list id (reader-ctc r)))
     #:with (offer ...) (offers-of forms)
     #:with definition
     (instance-definition
      stx
      #:definer #'define-callback
      #:name #'name
      #:arguments (attribute header.id)
      #:formals #'header.formals
      #:contract (attribute option.ctc)
      #:predicate (attribute option.pred)
      #:definitions (definitions-of forms)
      #:fields (declared-fields forms)
      #:forward #f
      #:methods (methods-of forms)
      #:later-context #'(with-any-hook-context)
      #:properties
      (lambda (access)
        #`(#,@(stored-methods access)
           #:property prop:callback
           (callback-property '#,(attribute option.kind) (gensym 'name) #:name 'name offer ...)))
      #:extra-methods
      (lambda (_access)
        (if (null? (contents-of 'define-state-key forms))
            #'([state-key (lambda (_self) (symbol->string 'name))])
            #'())))
     #'(begin
         definition
         (define reader-name
           (callback-reader 'reader-name 'domain domain (method-of 'reader-key))) ...
         (provide (contract-out [exported (-> domain result/c)])) ...)]))
