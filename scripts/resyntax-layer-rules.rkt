#lang racket/base

(require (only-in racket/list append-map check-duplicates splitf-at)
         (only-in racket/match match match-define match-define-values)
         (only-in resyntax/base define-refactoring-rule define-refactoring-suite)
         ;; whole-module on purpose: the patterns need bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in threading ~>)
         (only-in torch with-no-grad)
         (only-in torch/nn
                  define-field define-field* define-forward define-layer define-on-move
                  with-mode)
         (only-in torch/private/definer entry-formals init-formals layer-fields)
         (only-in torch/train define-callback define-init define-trainer))

(provide layer-rules)

(define-namespace-anchor here)

(define known-modules
  (for/list ([name (in-list '(racket/base racket/list racket/math torch torch/foreign torch/nn))])
    (define namespace (namespace-anchor->empty-namespace here))
    (parameterize ([current-namespace namespace])
      (namespace-require name))
    namespace))

(define (known-procedure? id)
  (for/or ([namespace (in-list known-modules)])
    (parameterize ([current-namespace namespace])
      (define known (namespace-symbol->identifier (syntax-e id)))
      (and (free-identifier=? id known)
           (with-handlers ([exn:fail? (lambda (_) #f)])
             (procedure? (eval known)))))))

(define binding-forms
  (list #'let #'let* #'letrec #'let-values #'for #'for* #'for/list #'for*/list))

(define nonbinding-forms
  (list* #'for/fold #'when #'unless #'if #'cond #'case #'and #'or #'with-no-grad binding-forms))

(define known-forms
  (list* #'define #'define-values #'match-define #'match #'lambda #'λ #'begin #'else #'~>
         #'with-mode nonbinding-forms))

(define (one-of? id forms) (member id forms free-identifier=?))

(define (symbols-in stx)
  (let loop ([v (if (syntax? stx) (syntax->datum stx) stx)])
    (match v
      [(? symbol?) (list v)]
      [(cons a b) (append (loop a) (loop b))]
      [(? vector?) (append-map loop (vector->list v))]
      [_ '()])))

(define (mentions? stx names)
  (define mentioned (symbols-in stx))
  (for/or ([name (in-list names)]) (memq name mentioned)))

(define (subforms stx)
  (syntax-parse stx
    [(first . rest) (cons #'first (subforms #'rest))]
    [() '()]
    [last (list #'last)]))

(define (bound-names stx)
  (define here
    (syntax-parse stx
      #:literals (define for/fold)
      [(define header . _) (symbols-in #'header)]
      [(for/fold ([accumulator . _] ...) ([names . _] ...) . _)
       (symbols-in #'(accumulator ... names ...))]
      [(form:id (~optional loop:id) ([names . _] ...) . _)
       #:when (one-of? #'form binding-forms)
       (symbols-in #'((~? loop) names ...))]
      [_ '()]))
  (syntax-parse stx
    [(_ . _) (append here (append-map bound-names (subforms stx)))]
    [_ here]))

(define (assigns-no-field? stx fields locals)
  (define (value-name? id)
    (or (memq (syntax-e id) fields) (memq (syntax-e id) locals) (known-procedure? id)))
  (define (applies-procedure? step)
    (syntax-parse step
      [(~or* head:id (head:id . _)) (value-name? #'head)]
      [_ #t]))
  (let safe? ([stx stx])
    (syntax-parse stx
      [(head:id . rest)
       (or (not (mentions? #'rest fields))
           (and (syntax-parse stx
                  #:literals (~>)
                  [(~> _ step ...) (andmap applies-procedure? (attribute step))]
                  [_ (or (one-of? #'head known-forms) (value-name? #'head))])
                (andmap safe? (subforms #'rest))))]
      [(_ . _) (andmap safe? (subforms stx))]
      [_ #t])))

(define data-procedures
  '(+ - * / add1 sub1 quotient remainder modulo max min expt sqrt list list* cons vector box hash
    hasheq string-append format length not zeros ones randn rand full arange children-by-index
    children-by-key parameters-by-key))

(define (layer-constructor? id)
  (and (~> id syntax-e symbol->string (string-ref 0) char-upper-case?)
       (known-procedure? id)))

(define (not-a-procedure? value)
  (syntax-parse value
    #:literals (if and or)
    [(if _ then else) (and (not-a-procedure? #'then) (not-a-procedure? #'else))]
    [(and _ ... last) (not-a-procedure? #'last)]
    [(or one ...) (andmap not-a-procedure? (attribute one))]
    [(head:id . _)
     (or (layer-constructor? #'head)
         (and (memq (syntax-e #'head) data-procedures) (known-procedure? #'head) #t))]
    [_ (not (or (symbol? (syntax-e value)) (pair? (syntax-e value))))]))

(define (closes-over-nothing? value variables forms)
  (syntax-parse value
    #:literals (or)
    [name:id (andmap (lambda (form) (leaves-plain? form (syntax-e #'name))) forms)]
    [(or one ...) (andmap (lambda (v) (closes-over-nothing? v variables forms)) (attribute one))]
    [_ (or (not-a-procedure? value) (not (mentions? value variables)))]))

(define (leaves-plain? form name)
  (and (not (assigns-directly? form (list name)))
       (match form
         [(definition names stx)
          #:when (memq name names)
          (syntax-parse stx
            #:literals (define)
            [(define _:id value) (not-a-procedure? #'value)]
            [_ #f])]
         [_ #t])))

(struct assignment (field value))
(struct definition (names stx))
(struct statement (stx))

(define (function-name header)
  (syntax-parse header
    [(name:id . _) #'name]
    [(inner . _) (function-name #'inner)]))

(define (parse-constructor-form form fields)
  (syntax-parse form
    #:literals (define define-values match-define set!)
    [(set! name:id value:expr)
     #:when (memq (syntax-e #'name) fields)
     (assignment #'name #'value)]
    [(define name:id _) (definition (list (syntax-e #'name)) form)]
    [(define (~and header (_ . _)) . _)
     (definition (list (syntax-e (function-name #'header))) form)]
    [(define-values (name:id ...) _) (definition (map syntax-e (attribute name)) form)]
    [(match-define pattern _) (definition (symbols-in #'pattern) form)]
    [(head:id . _)
     #:when (or (one-of? #'head nonbinding-forms) (known-procedure? #'head))
     (statement form)]
    [_ #f]))

(define (form-content form)
  (match form
    [(assignment _ value) value]
    [(or (definition _ stx) (statement stx)) stx]))

(define (assigned-names forms)
  (for/list ([form (in-list forms)] #:when (assignment? form))
    (syntax-e (assignment-field form))))

(define (defined-names forms)
  (append-map definition-names (filter definition? forms)))

(define (in-field-order? fields assigned)
  (equal? assigned (filter (lambda (name) (memq name assigned)) fields)))

(define (assigned-before-use? forms absent)
  (match forms
    ['() #t]
    [(cons form more)
     (and (not (mentions? (form-content form) (append absent (assigned-names forms))))
          (assigned-before-use? more absent))]))

(define (assigns-directly? form names)
  (let loop ([v (syntax->datum (form-content form))])
    (match v
      [(cons 'set! (cons name _)) #:when (memq name names) #t]
      [(cons a b) (or (loop a) (loop b))]
      [_ #f])))

(define (values-apart-from-fields? forms fields variables)
  (for/fold ([derived (remove* variables fields)] [apart? #t] #:result apart?)
            ([form (in-list forms)])
    (define content (form-content form))
    (define from-field? (mentions? content derived))
    (match form
      [(assignment _ value)
       (values derived (and apart? (not from-field?) (closes-over-nothing? value variables forms)))]
      [_ (values (if from-field?
                     (append (filter (lambda (name) (memq name variables)) (symbols-in content))
                             derived)
                     derived)
                 apart?)])))

(define (constructor-rewritable? fields arguments forms)
  (define assigned (assigned-names forms))
  (define defined (defined-names forms))
  (define absent (remove* (append assigned arguments) fields))
  (and (not (check-duplicates assigned))
       (not (check-duplicates (append assigned arguments)))
       (not (ormap (lambda (name) (memq name fields)) defined))
       (in-field-order? fields assigned)
       (assigned-before-use? forms absent)
       (not (ormap (lambda (form) (assigns-directly? form fields)) forms))
       (values-apart-from-fields? forms fields (append arguments defined))))

(define-syntax-class forward-formals
  #:attributes ((name 1) (default 1))
  (pattern ((~or* bare:id [optional:id value:expr] [checked:id (~datum :) _] _:keyword) ...
            . (~or* () rest:id))
    #:with (name ...) #'((~? bare) ... (~? optional) ... (~? checked) ... (~? rest))
    #:with (default ...) #'((~? value) ...)))

(define (later-bodies-rewritable? fields variables formals body moved)
  (define unseen (remove* fields variables))
  (syntax-parse formals
    [:forward-formals
     (define names (map syntax-e (attribute name)))
     (and (not (mentions? #'(default ...) unseen))
          (not (mentions? body (remove* names unseen)))
          (not (mentions? moved unseen))
          (assigns-no-field? #`(#,formals . #,body) fields (append names (bound-names body)))
          (assigns-no-field? moved fields (bound-names moved)))]
    [_ #f]))

(define (rewritten-constructor fields arguments forms)
  (define (declared field)
    (if (memq (syntax-e field) arguments) #`(define-field #,field) #`(define-field #,field #f)))
  (match forms
    ['() (map declared fields)]
    [(cons (assignment name value) more)
     (define (before? field) (not (eq? (syntax-e field) (syntax-e name))))
     (match-define-values (before (cons _ after)) (splitf-at fields before?))
     (append (map declared before)
             (cons #`(define-field #,name #,value) (rewritten-constructor after arguments more)))]
    [(cons form more)
     (cons (form-content form) (rewritten-constructor fields arguments more))]))

(define (field-clauses form)
  (syntax-parse form
    #:literals (define-field define-field*)
    [(define-field name:id value:expr) (list #'[name value])]
    [(define-field* [name:id value:expr] ...) (syntax->list #'([name value] ...))]
    [_ #f]))

(define (adjacent-fields-joined forms)
  (define-values (fields others) (splitf-at forms field-clauses))
  (define joined
    (match fields
      [(list _ _ _ ...) (list #`(define-field* #,@(append-map field-clauses fields)))]
      [_ fields]))
  (match others
    ['() joined]
    [(cons other more) (append joined (list other) (adjacent-fields-joined more))]))

(define-refactoring-rule field-list-to-define-field
  #:description
  "Write the constructor's header after `define-layer`, and each field where the constructor makes it, with `define-field`."
  #:literals (define-layer)
  (define-layer name:id (~var field (layer-fields #f))
    (~alt (~optional (~seq #:init init:init-formals init-body:expr ...))
          (~optional (~seq #:contract contract:expr))
          (~optional (~seq #:predicate predicate:id))
          (~optional (~seq #:on-move moved-body:expr ...+)))
    ...
    #:forward (~and formals (~var _ (entry-formals "forward"))) body:expr ...+)
  #:do [(define fields (map syntax-e (attribute field.id)))
        (define arguments (if (attribute init) (map syntax-e (attribute init.id)) fields))
        (define forms
          (map (lambda (form) (parse-constructor-form form fields))
               (or (attribute init-body) '())))]
  #:when (andmap values forms)
  #:when (constructor-rewritable? fields arguments forms)
  #:when (later-bodies-rewritable? fields (append arguments (defined-names forms))
                                   #'formals #'(body ...) #'((~? (~@ moved-body ...))))
  #:with (form ...)
  (~> (attribute field.id) (rewritten-constructor arguments forms) adjacent-fields-joined)
  #:with constructor-formals #'(~? init.formals ((~@ field.decl ...) ...))
  (define-layer (name . constructor-formals)
    (~? (~@ #:contract contract))
    (~? (~@ #:predicate predicate))
    form ...
    (~? (define-on-move moved-body ...))
    (define-forward formals body ...)))

(define-splicing-syntax-class definer-option
  (pattern (~seq keyword:keyword value)
    #:with (part ...) #'(keyword value)))

(define-refactoring-rule trainer-field-list-to-define-field
  #:description
  "Write the constructor's header after the definer, and each field where the constructor makes it, with `define-field`."
  #:literals (define-callback define-init define-trainer)
  ((~and definer (~or* define-callback define-trainer)) name:id (~var field (layer-fields #f))
    option:definer-option ...
    (~alt (~optional (define-init init:init-formals init-body:expr ...))
          (~and later (~not (define-init . _))))
    ...)
  #:do [(define fields (map syntax-e (attribute field.id)))
        (define arguments (if (attribute init) (map syntax-e (attribute init.id)) fields))
        (define forms
          (map (lambda (form) (parse-constructor-form form fields))
               (or (attribute init-body) '())))]
  #:when (andmap values forms)
  #:when (constructor-rewritable? fields arguments forms)
  #:when (not (mentions? #'(later ...)
                         (remove* fields (append arguments (defined-names forms)))))
  #:with (form ...)
  (~> (attribute field.id) (rewritten-constructor arguments forms) adjacent-fields-joined)
  #:with constructor-formals #'(~? init.formals ((~@ field.decl ...) ...))
  (definer (name . constructor-formals) (~@ option.part ...) ... form ... later ...))

(define-refactoring-rule adjacent-define-field-to-define-field*
  #:description "Write adjacent fields as one `define-field*`."
  #:literals (define-layer)
  (define-layer (~and header (_ . _)) form ...)
  #:with (joined ...) (adjacent-fields-joined (attribute form))
  #:when (< (length (attribute joined)) (length (attribute form)))
  (define-layer header joined ...))

(define-refactoring-suite layer-rules
  #:rules (adjacent-define-field-to-define-field*
           field-list-to-define-field
           trainer-field-list-to-define-field))
