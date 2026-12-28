#lang racket/base

(require (only-in racket/list append-map check-duplicates splitf-at)
         (only-in racket/match match)
         (only-in resyntax/base define-refactoring-rule define-refactoring-suite)
         ;; whole-module on purpose: the patterns need bindings only-in
         ;; would strip
         syntax/parse/pre
         (only-in torch/nn
                  define-field define-field* define-forward define-layer define-on-move)
         (only-in torch/private/definer entry-formals init-formals layer-fields))

(provide layer-rules)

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

(define (assigns? stx names)
  (let loop ([v (syntax->datum stx)])
    (match v
      [(list 'set! (? symbol? name) _) #:when (memq name names) #t]
      [(cons a b) (or (loop a) (loop b))]
      [_ #f])))

(define (defined-names form)
  (syntax-parse form
    #:literals (define define-values)
    [(define (~or* name:id (~and header (_ . _))) . _)
     (list (syntax-e (if (attribute name) #'name (function-name #'header))))]
    [(define-values (name:id ...) _) (map syntax-e (attribute name))]
    [(head:id . _)
     #:when (regexp-match? #rx"define|struct|^begin" (symbol->string (syntax-e #'head)))
     (symbols-in form)]
    [_ '()]))

(define (function-name header)
  (syntax-parse header
    [(name:id . _) #'name]
    [(inner . _) (function-name #'inner)]))

(define ((assignment-to fields) form)
  (syntax-parse form
    #:literals (set!)
    [(set! name:id value:expr) #:when (memq (syntax-e #'name) fields) (list #'name #'value)]
    [_ #f]))

(define (constructor-forms fields arguments body)
  (define names (map syntax-e fields))
  (define assignment (assignment-to names))
  (define assignments (filter values (map assignment body)))
  (define assigned (map (lambda (a) (syntax-e (car a))) assignments))
  (define absent (remove* (append assigned arguments) names))
  (define (parts form) (cond [(assignment form) => cadr] [else form]))
  (define (declared field)
    (if (memq (syntax-e field) arguments) #`(define-field #,field) #`(define-field #,field #f)))
  (define used-too-early?
    (for/fold ([later assigned] [early? #f] #:result early?) ([form (in-list body)])
      (values (cond [(assignment form) (cdr later)] [else later])
              (or early? (mentions? (parts form) later)))))
  (cond
    [(or used-too-early?
         (check-duplicates assigned)
         (mentions? assigned arguments)
         (not (equal? assigned (filter (lambda (name) (memq name assigned)) names)))
         (for/or ([form (in-list body)])
           (or (assigns? (parts form) names)
               (mentions? form absent)
               (mentions? (defined-names form) names))))
     #f]
    [else
     (let loop ([body body] [fields fields])
       (match body
         ['() (map declared fields)]
         [(cons form more)
          (match (assignment form)
            [(list name value)
             (define-values (before from)
               (splitf-at fields (lambda (field) (not (eq? (syntax-e field) (syntax-e name))))))
             (append (map declared before)
                     (list #`(define-field #,name #,value))
                     (loop more (cdr from)))]
            [#f (cons form (loop more fields))])]))]))

(define (same-names-later? fields arguments body entries)
  (define locals (remove* fields (append arguments (append-map defined-names body))))
  (for/and ([entry (in-list entries)])
    (match entry
      [(list bound forms)
       (not (or (mentions? forms (remove* bound locals)) (assigns? forms fields)))])))

(define (formal-names formals)
  (syntax-parse formals
    [((~or* name:id [name:id . _] _:keyword) ... . (~or* () rest:id))
     (map syntax-e (append (filter values (attribute name))
                           (if (attribute rest) (list #'rest) '())))]))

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
        (define arguments
          (if (attribute init) (map syntax-e (attribute init.id)) fields))
        (define constructor (or (attribute init-body) '()))]
  #:when (same-names-later?
          fields arguments constructor
          (list (list (formal-names #'formals) #'(formals body ...))
                (list '() #'((~? (~@ moved-body ...))))))
  #:do [(define forms (constructor-forms (attribute field.id) arguments constructor))]
  #:when forms
  #:with (form ...) (adjacent-fields-joined forms)
  #:with constructor-formals #'(~? init.formals ((~@ field.decl ...) ...))
  (define-layer (name . constructor-formals)
    (~? (~@ #:contract contract))
    (~? (~@ #:predicate predicate))
    form ...
    (~? (define-on-move moved-body ...))
    (define-forward formals body ...)))

(define-refactoring-rule adjacent-define-field-to-define-field*
  #:description "Write adjacent fields as one `define-field*`."
  #:literals (define-layer)
  (define-layer (~and header (_ . _)) form ...)
  #:with (joined ...) (adjacent-fields-joined (attribute form))
  #:when (< (length (attribute joined)) (length (attribute form)))
  (define-layer header joined ...))

(define-refactoring-suite layer-rules
  #:rules (adjacent-define-field-to-define-field*
           field-list-to-define-field))
