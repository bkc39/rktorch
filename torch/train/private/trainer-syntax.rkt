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
                       (only-in "trainer-forms.rkt"
                                define-best-checkpoint define-callbacks define-hook define-hparams
                                define-init define-last-checkpoints define-optimizers
                                define-predict-step define-reader define-state-key
                                define-test-step define-training-step define-validation-step)
                       (only-in (submod "trainer-forms.rkt" expansion)
                                callback-reader with-any-hook-context with-hook-context)
                       (only-in "types.rkt"
                                callback-property callback? method-of prop:callback prop:trainer
                                trainer-info))
         (only-in racket/list append* append-map check-duplicates filter-not)
         (only-in racket/match match match-define)
         (only-in racket/syntax format-id generate-temporary)
         ;; whole-module on purpose: the expansion needs bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in threading ~>>)
         (only-in "../../nn/private/definer-expansion.rkt"
                  accessors-kept accessors-methods accessors-read accessors-write! code-body
                  code-body-key code-body? instance-definition region)
         (only-in "../../nn/private/definer-forms.rkt"
                  check-body-forms check-options-first constructor-form-definitions
                  constructor-form? constructor-header declared-fields later-body
                  later-body-contents later-body-kind later-body-of? later-body-stx
                  later-body? parse-constructor-form)
         (only-in "../../private/definer.rkt"
                  contract-placement-problem entry-formals exported-predicate forward-formal)
         (only-in "hooks.rkt" hook-arity-problem hook-for-side))

(provide callback-definition
         hook-header
         hook-params
         reader-form
         step-formals
         trainer-definition
         trainer-options)

(define-syntax-class callback-kind
  #:description "callback kind (plain, monitor or checkpoint)"
  #:opaque
  (pattern (~or* (~datum plain) (~datum monitor) (~datum checkpoint))))

(define-splicing-syntax-class (trainer-options side) ;; noqa
  #:description "options"
  #:attributes (ctc pred automatic? kind)
  (pattern (~seq (~alt (~optional (~seq #:contract ~! ctc:expr)
                                  #:too-many "#:contract appears twice")
                       (~optional (~seq #:predicate ~! pred:id)
                                  #:too-many "#:predicate appears twice")
                       (~optional (~seq #:automatic-optimization? ~!
                                        (~fail #:when (eq? side 'callback)
                                               "#:automatic-optimization? is a define-trainer option")
                                        automatic:boolean)
                                  #:too-many "#:automatic-optimization? appears twice"
                                  #:defaults ([automatic #'#t]))
                       (~optional (~seq #:kind ~!
                                        (~fail #:when (eq? side 'trainer)
                                               "#:kind is a define-callback option")
                                        kind-name:callback-kind)
                                  #:too-many "#:kind appears twice"
                                  #:defaults ([kind-name #'plain])))
                 ...)
    #:attr automatic? (syntax-e #'automatic)
    #:attr kind (syntax-e #'kind-name)))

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
  #:description "a hook name"
  #:attributes (hook)
  (pattern id:id
    #:do [(define-values (h problem) (hook-for-side (syntax-e #'id) side))]
    #:fail-when problem problem
    #:attr hook h))

(define-syntax-class (hook-header side) ;; noqa
  #:description "a hook header, (hook-id formal ...)"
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
  (code-body hook hook (region form #`(with-hook-context #,hook) #f)
             1 #`(#,(generate-temporary 'run) . #,formals) body))

(define (read-only key form body)
  (code-body key form (region form #f "the body") 0 #'() body))

(define (reading form)
  (syntax-parse form
    #:context (list 'define-reader form)
    [r:reader-form
     (reader (generate-temporary #'r.id) #'define-reader (region #'define-reader #f "a reader")
             0 #'() #'(r.body ...) #'r.id (attribute r.ctc))]))

(define-literal-set trainer-forms
  #:for-template
  (define-callbacks define-forward define-hparams define-optimizers define-predict-step
    define-test-step define-training-step define-validation-step))

(define-literal-set callback-forms
  #:for-template
  (define-best-checkpoint define-last-checkpoints define-reader define-state-key))

(define ((trainer-body name automatic?) form)
  (define (step hook kind)
    (syntax-parse form
      [(_ formals:step-formals body:expr ...+) (in-hook hook kind #'formals #'(body ...))]))
  (syntax-parse form
    #:literal-sets (trainer-forms)
    [(define-forward ~! (~and formals (~var _ (entry-formals "forward"))) body:expr ...+)
     (code-body 'define-forward name (region #'define-forward #f #f) 0 #'formals #'(body ...))]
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
    #:literal-sets (callback-forms)
    [(define-state-key ~! key:expr)
     (read-only #'state-key #'define-state-key #'((checked-state-key key)))]
    [(define-last-checkpoints ~! body:expr ...+)
     (read-only #'last-checkpoints #'define-last-checkpoints
                #'((checked-last-checkpoints (let () body ...))))]
    [(define-best-checkpoint ~! body:expr ...+)
     (read-only #'best-checkpoint #'define-best-checkpoint
                #'((checked-best-checkpoint (let () body ...))))]
    [(define-reader . _) (reading form)]))

(define-syntax-class (form-in forms?)
  #:attributes (kind)
  (pattern (head:id . _)
    #:when (forms? #'head)
    #:do [(match-define (list _ defined-as _ ...) (identifier-binding #'head))]
    #:attr kind defined-as))

(define trainer-form? (literal-set->predicate trainer-forms))
(define callback-form? (literal-set->predicate callback-forms))

(define ((parse-form side arguments parse-body) form)
  (define-values (definer own? foreign?)
    (match side
      ['trainer (values 'define-trainer trainer-form? callback-form?)]
      ['callback (values 'define-callback callback-form? trainer-form?)]))
  (define (belongs-to kind owners)
    (raise-syntax-error definer (format "~a is a ~a form" kind owners) form))
  (syntax-parse form
    #:literals (define-forward define-hook define-init define-on-move)
    [(define-hook . _)
     (syntax-parse form
       #:context (list 'define-hook form)
       [(_ (~var header (hook-header side)) body:expr ...+)
        (later-body 'define-hook
                    (in-hook #'header.id #'define-hook #'header.formals #'(body ...)) form)])]
    [(define-init . _)
     (raise-syntax-error
      'define-init
      "not allowed with a header; put the arguments in the header and the code in the body" form)]
    [(define-on-move . _) (belongs-to 'define-on-move "define-layer")]
    [(~var own (form-in own?)) (later-body (attribute own.kind) (parse-body form) form)]
    [(define-forward . _) (belongs-to 'define-forward "define-layer or define-trainer")]
    [(~var foreign (form-in foreign?))
     (belongs-to (attribute foreign.kind)
                 (if (eq? side 'trainer) "define-callback" "define-trainer"))]
    [_ (parse-constructor-form form arguments)]))

(define (contents-of kind forms)
  (map later-body-contents (filter (later-body-of? kind) forms)))

(define (methods-of forms)
  (~>> (filter later-body? forms)
       (filter-not (later-body-of? 'define-forward))
       (map later-body-contents)
       (filter code-body?)))

(define (definitions-of forms)
  (append-map constructor-form-definitions (filter constructor-form? forms)))

(define (check-defined-once stx form ids)
  (define twice (check-duplicates ids eq? #:key syntax-e))
  (when twice
    (raise-syntax-error form (format "~a is defined twice" (syntax-e twice)) stx twice)))

(define (check-hooks stx forms)
  (check-defined-once stx 'define-hook (map code-body-key (contents-of 'define-hook forms))))

(define-syntax-class (field-of name fields)
  #:description "a field name"
  (pattern id:id
    #:fail-unless (member (syntax-e #'id) (map syntax-e fields))
    (format "~a is not a field of ~a; declare it with define-field"
            (syntax-e #'id) (syntax-e name))))

(define (hparams-of stx name forms fields)
  (syntax-parse (append* (contents-of 'define-hparams forms))
    #:context (list 'define-hparams stx)
    [((~var hparam (field-of name fields)) ...) (map syntax-e (attribute hparam))]))

(define (stored-methods access)
  #`(#:property prop:layer-methods (lambda (self) (#,(accessors-methods access) self))))

(define ((trainer-properties kinds automatic? hparams) access)
  #`(#,@(stored-methods access)
     #:property prop:trainer (trainer-info '#,kinds #,automatic? '#,hparams)))

(define ((hparam-methods name hparams) access)
  (define/syntax-parse (hparam ...) hparams)
  (define/syntax-parse (read ...) (map (accessors-read access) hparams))
  (define/syntax-parse (write! ...) (map (accessors-write! access) hparams))
  (define/syntax-parse arguments-of ((accessors-kept access) 'arguments))
  #`([hyperparameters
      (lambda (self)
        (hash-set* (readable-arguments (arguments-of self))
                   (~@ 'hparam (read self)) ...))]
     [init-arguments arguments-of]
     [set-hyperparameter!
      (lambda (self key value)
        (case key
          [(hparam) (write-field! '#,name self 'hparam read write! value)] ...))]))

(define ((hparam-check name hparams fields) field-values)
  (define value-of (make-immutable-hasheq (map cons (map syntax-e fields) field-values)))
  #`(checked-hparams! '#,name '#,hparams
                      (list #,@(map (lambda (hparam) (hash-ref value-of hparam)) hparams))))

(define (trainer-definition stx)
  (syntax-parse stx
    [(_ header:constructor-header (~var option (trainer-options 'trainer)) form ...)
     #:do [(check-options-first stx (attribute form)
                                '(#:contract #:predicate #:automatic-optimization?))
           (define automatic? (attribute option.automatic?))
           (define forms
             (map (parse-form 'trainer (attribute header.id)
                              (trainer-body #'header.name automatic?))
                  (attribute form)))
           (check-body-forms stx forms #:repeatable '(define-hook))
           (check-hooks stx forms)
           (define kinds (map later-body-kind (filter later-body? forms)))
           (define fields (declared-fields forms))
           (define hparams (hparams-of stx #'header.name forms fields))]
     (instance-definition
      stx
      #:definer #'define-trainer
      #:name #'header.name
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
      #:properties (trainer-properties kinds automatic? hparams)
      #:extra-methods (hparam-methods #'header.name hparams)
      #:check (hparam-check #'header.name hparams fields))]))

(define (offer? form)
  (ormap (lambda (kind) ((later-body-of? kind) form))
         '(define-last-checkpoints define-best-checkpoint)))

(define (offers-of forms)
  (define (offer kind keyword key)
    (if (null? (contents-of kind forms))
        #'()
        #`(#,keyword (method-of '#,key))))
  #`(#,@(offer 'define-last-checkpoints '#:last-offer 'last-checkpoints)
     #,@(offer 'define-best-checkpoint '#:best-offer 'best-checkpoint)))

(define ((callback-properties kind name offers) access)
  #`(#,@(stored-methods access)
     #:property prop:callback
     (callback-property '#,kind (gensym '#,name) #:name '#,name #,@offers)))

(define ((default-state-key name forms) _access)
  (if (null? (contents-of 'define-state-key forms))
      #`([state-key (lambda (_self) (symbol->string '#,name))])
      #'()))

(define (callback-definition stx)
  (syntax-parse stx
    [(_ header:constructor-header (~var option (trainer-options 'callback)) form ...)
     #:do [(check-options-first stx (attribute form) '(#:contract #:predicate #:kind))
           (define forms
             (map (parse-form 'callback (attribute header.id) callback-body) (attribute form)))
           (check-body-forms stx forms #:repeatable '(define-hook define-reader))
           (check-hooks stx forms)
           (define kind (attribute option.kind))
           (define misplaced-offer (and (not (eq? kind 'checkpoint)) (findf offer? forms)))]
     #:fail-when (and misplaced-offer (later-body-stx misplaced-offer))
     (format "~a needs #:kind checkpoint" (later-body-kind misplaced-offer))
     #:do [(define readers (contents-of 'define-reader forms))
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
      #:properties (callback-properties kind #'name (offers-of forms))
      #:extra-methods (default-state-key #'name forms))
     #'(begin
         definition
         (define reader-name
           (callback-reader 'reader-name 'domain domain (method-of 'reader-key))) ...
         (provide (contract-out [exported (-> domain result/c)])) ...)]))
