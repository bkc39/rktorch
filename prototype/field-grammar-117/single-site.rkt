#lang racket/base
;; Prototype: constructor-shaped header, define-field, define-forward, define-on-move,
;; over the unmodified runtime of torch/nn/private.
(require (for-syntax racket/base racket/list racket/syntax syntax/parse syntax/free-vars
                     torch/private/definer)
         racket/list racket/stxparam racket/unsafe/ops
         torch/nn/private/layer-core
         torch/nn/private/layer-fields
         torch/nn/private/layer-containers
         torch/nn/private/field-walk
         torch/nn/parameter
         torch/nn/buffer
         (only-in racket/contract/base contract -> any any/c contract-out))
(provide define-layer2 define-field define-forward2 define-on-move)

(define-syntax (define-field s) (raise-syntax-error #f "only allowed directly inside define-layer" s))
(define-syntax (define-forward2 s) (raise-syntax-error #f "only allowed directly inside define-layer" s))
(define-syntax (define-on-move s) (raise-syntax-error #f "only allowed directly inside define-layer" s))

(define (registered? v) (or (layer? v) (Parameter? v) (Buffer? v) (Children%? v) (Parameters%? v)))
(define (entries-of v)
  (cond [(Children%? v) (map cdr (Children%-alist v))] [(Parameters%? v) (map cdr (Parameters%-alist v))] [else (list v)]))

(define (check-captured! who field-vals names vals)
  (define known (append-map entries-of field-vals))
  (for ([n names] [v vals])
    (when (and (registered? v) (not (memq v known)))
      (raise-arguments-error who "a constructor variable that a body uses holds a layer, parameter or buffer; declare it with define-field"
                             "variable" n))))
(define (check-closure! who name v mentioned)
  (when (and (procedure? v) (not (layer? v)))
    (for ([m mentioned] #:when (registered? (cdr m)))
      (raise-arguments-error who "a procedure made in the constructor uses a registered field; write it as a (define (name arg ...) ...) form"
                             "procedure" name "field" (car m)))))

(define (rebuild self child tensor seen who make names vals locals-of fill)
  (rebuilt-layer self #:memo seen #:child child #:tensor tensor #:who who
                 #:make make #:forward (registry-forward self) #:names names #:values vals #:fill fill))

(begin-for-syntax
  (define (symbols-in stx)
    (define h (make-hasheq))
    (let loop ([x stx])
      (cond [(syntax? x) (loop (syntax-e x))]
            [(symbol? x) (hash-set! h x #t)]
            [(pair? x) (loop (car x)) (loop (cdr x))]
            [(vector? x) (for ([y x]) (loop y))]))
    h)
  (define-syntax-class function-definition
    #:attributes (id) #:literals (define)
    (pattern (define (id:id . _) _ ...+)))
  (define-syntax-class ctor-args
    (pattern f:init-formals #:with (id ...) #'(f.id ...) #:with formals #'f.formals))
  ;; helpers mentioned, transitively, by the forms
  (define (mentioned-helpers helpers forms)
    (let loop ([kept '()] [rest helpers] [forms forms])
      (define-values (hit miss)
        (partition (lambda (h) (hash-ref (symbols-in forms) (syntax-e (car h)) #f)) rest))
      (if (null? hit) kept (loop (append kept hit) miss (map cdr hit)))))
  (define ((field-transformer self acc mut who field) stx)
    (syntax-parse stx #:literals (set!)
      [(set! _ v) #`(write-field! '#,who #,self '#,field #,acc #,mut v)]
      [(_ . args) (datum->syntax stx (cons #`(#,acc #,self) #'args) stx)]
      [_:id #`(#,acc #,self)]))
  (define ((with-mode-tx self) stx)
    (syntax-parse stx
      [(_ b:expr ...+) #`(let ([#,(datum->syntax stx 'mode) (layer-mode #,self)]) b ...)]))
  (define (assigned-in stx ids)
    (let loop ([x stx])
      (define e (if (syntax? x) (syntax-e x) x))
      (cond
        [(pair? e)
         (syntax-parse (if (syntax? x) x (datum->syntax #f x)) #:literals (set! quote quote-syntax)
           [(quote . _) #f] [(quote-syntax . _) #f]
           [(set! i:id _) #:when (member #'i ids free-identifier=?) #'i]
           [_ (or (loop (car e)) (loop (cdr e)))])]
        [else #f]))))

(define-syntax (finish stx)
  (syntax-parse stx
    [(_ probe:id outer:id who:id make:expr locals-of:id self:id
        (f:id ...) (acc:id ...) (mut:id ...) (arg:id ...)
        (helper ...) ((key:id entry-formals- [checked chk] ...) ...) (code-body ...) (ctor ...))
     (define outer-probe (syntax-local-value #'outer))
     (define strip (make-syntax-delta-introducer #'probe outer-probe))
     (define (ctor-local? v) (not (free-identifier=? v (strip v 'remove))))
     (define helpers (for/list ([h (syntax->list #'(helper ...))])
                       (syntax-parse h [x:function-definition (cons #'x.id #'x)])))
     (define expanded
       (for/list ([formals (syntax->list #'(entry-formals- ...))]
                  [checks (syntax->list #'(([checked chk] ...) ...))]
                  [body (syntax->list #'(code-body ...))])
         (define hs (map cdr (mentioned-helpers helpers (list body formals))))
         (with-syntax ([(h ...) hs] [(b ...) body] [fs formals] [([c k] ...) checks])
           (local-expand
            #`(lambda (self kws kw-args inputs)
                (let-syntax ([f (make-set!-transformer
                                 (field-transformer (quote-syntax self) (quote-syntax acc) (quote-syntax mut) 'who 'f))] ...)
                  (syntax-parameterize ([with-mode (with-mode-tx (quote-syntax self))])
                    (let ()
                      h ...
                      (keyword-apply #,(syntax-property #'(lambda fs (let ([c (k c)] ...) b ...)) 'inferred-name (syntax-e #'who))
                                     kws kw-args inputs)))))
            'expression '()))))
     (define captured
       (remove-duplicates (filter ctor-local? (append-map (lambda (e) (free-vars e)) expanded)) free-identifier=?))
     (for ([e expanded])
       (define bad (assigned-in e captured))
       (when bad (raise-syntax-error 'define-layer (format "a body cannot set! the constructor variable ~a; declare it with define-field" (syntax-e bad)) bad)))
     (define known (append (syntax->list #'(f ...)) (syntax->list #'(arg ...)) captured))
     (define (definition-of c)
       (for/first ([form (syntax->list #'(ctor ...))]
                   #:when (hash-ref (symbols-in form) (syntax-e c) #f)
                   #:when (syntax-parse form #:literals (define set!) [(define (_ . _) . _) #f] [_ #t])) form))
     (define (closure-check c)
       (define form (definition-of c))
       (cond [form
              (define syms (symbols-in (cons form (map cdr (mentioned-helpers helpers (list form))))))
              (define ms (filter (lambda (k) (and (not (free-identifier=? k c)) (hash-ref syms (syntax-e k) #f))) known))
              #`(check-closure! 'who '#,c #,c (list #,@(map (lambda (m) #`(cons '#,m #,m)) ms)))]
             [else #'(void)]))
     (with-syntax ([(cap ...) captured]
                   [(i ...) (range (length captured))]
                   [(cc ...) (map closure-check (remove-duplicates (append captured (syntax->list #'(f ...))) free-identifier=?))])
       (define codes
         (for/list ([e expanded])
           (syntax-parse e #:literal-sets (kernel-literals)
             [(#%plain-lambda (s . more) b)
              #'(#%plain-lambda (s . more)
                  (let-values ([(cap) (unsafe-vector-ref (locals-of s) 'i)] ...) b))])))
       (when (getenv "SHOW") (eprintf "~a captures ~a\n" (syntax-e #'who) (map syntax-e captured)))
       (with-syntax ([(code ...) codes])
         #`(let ([fields (list f ...)])
             (check-captured! 'who fields '(cap ...) (list cap ...))
             cc ...
             (let ([codes (list (cons 'key (entry-procedure code)) ...)])
               (define m (make (cdr (assq 'forward codes)) (vector cap ...) (cdr (or (assq 'on-move codes) '(#f . #f))) fields))
               m))))]))

(define-syntax (define-layer2 stx)
  (define-syntax-class form
    #:literals (define-field define-forward2 define-on-move)
    #:attributes (field ctor code)
    (pattern (define-field i:id e:expr) #:attr field #'i #:attr ctor #'(define i e) #:attr code #f)
    (pattern (define-field i:id) #:attr field #'i #:attr ctor #f #:attr code #f)
    (pattern (define-forward2 (~var fs (entry-formals "forward")) b:expr ...+)
      #:attr field #f #:attr ctor #f #:attr code (list #'forward #'fs #'(b ...) (attribute fs.id) (attribute fs.ctc) #'(fs.id ... fs.kw-decl ... . (~? fs.restarg ()))))
    (pattern (define-on-move b:expr ...+)
      #:attr field #f #:attr ctor #f #:attr code (list #'on-move #'() #'(b ...) '() '() #'()))
    (pattern other #:attr field #f #:attr ctor #'other #:attr code #f))
  (syntax-parse stx
    [(_ (name:id . args:ctor-args) (~optional (~seq #:contract ctc)) x:form ...)
     #:do [(define fields (filter values (attribute x.field)))
           (define ctors (filter values (attribute x.ctor)))
           (define codes (filter values (attribute x.code)))
           (define dup (check-duplicates fields bound-identifier=?))]
     #:fail-when dup "field declared twice"
     #:with (field ...) fields
     #:with (ctor ...) ctors
     #:with (helper ...) (filter (lambda (c) (syntax-parse c [_:function-definition #t] [_ #f])) ctors)
     #:with (ctor-kept ...)
     (let* ([hs (for/list ([h (syntax->list #'(helper ...))]) (syntax-parse h [x:function-definition (cons #'x.id #'x)]))]
            [others (remq* (map cdr hs) ctors)]
            [by-ctor (map cdr (mentioned-helpers hs others))]
            [code-stx (map (lambda (c) (list (second c) (third c))) codes)]
            [by-code (map cdr (mentioned-helpers hs code-stx))])
       (filter (lambda (c) (or (not (memq c (map cdr hs))) (memq c by-ctor) (not (memq c by-code)))) ctors))
     #:with sid (generate-temporary #'name)
     #:with sid? (format-id #'sid "~a?" #'sid)
     #:with (acc ...) (map (lambda (f) (format-id #'sid "~a-~a" #'sid f)) fields)
     #:with (mut ...) (map (lambda (f) (format-id #'sid "set-~a-~a!" #'sid f)) fields)
     #:with (fname ...) (map (lambda (f) (symbol->string (syntax-e f))) fields)
     #:with (filled ...) (generate-temporaries fields)
     #:with locals-of (format-id #'sid "~a-~a" #'sid 'locals%)
     #:with set-locals (format-id #'sid "set-~a-~a!" #'sid 'locals%)
     #:with moved-of (format-id #'sid "~a-~a" #'sid 'moved%)
     #:with name? (format-id #'name "~a?" #'name)
     #:with ((key body formals (chk-pair ...) (chk-def ...)) ...)
     (for/list ([c codes])
       (define-values (pairs defs)
         (for/lists (ps ds) ([i (fourth c)] [k (fifth c)] #:when k)
           (define g (generate-temporary i))
           (values #`[#,i #,g] #`(define #,g (contract (-> #,k any) values 'name 'caller 'name (quote-syntax name))))))
       (list (first c) (third c) (sixth c) pairs defs))
     #:with moved-prop (if (assq 'on-move (map (lambda (c) (cons (syntax-e (car c)) #t)) codes))
                           #'(#:property prop:on-move (lambda (self) ((moved-of self) self))) #'())
     #:with (mp ...) #'moved-prop
     #:with export (if (attribute ctc) (contract-export stx #'name #'name? #'ctc #f) #'(begin))
     #'(begin
         (struct sid registry ([locals% #:mutable] moved% [field #:mutable] ...)
           #:reflection-name 'name
           mp ...
           #:property prop:rebuilder
           (lambda (self child tensor seen)
             (define locals (locals-of self))
             (define n (vector-length locals))
             (rebuild self child tensor seen 'name
                      (lambda (fwd ps bs cs mode . vals) (apply sid fwd ps bs cs mode #f (moved-of self) (drop vals n)))
                      (append (for/list ([i n]) (format "~a" i)) '(fname ...))
                      (append (vector->list locals) (list (acc self) ...))
                      #f
                      (lambda (copy . vals)
                        (define-values (ls fs) (split-at vals n))
                        (set-locals copy (list->vector ls))
                        (apply (lambda (filled ...) (mut copy filled) ... (void)) fs)))))
         (define name? sid?)
         chk-def ... ...
         (define-syntax outer (quote-syntax probe))
         (define (name . args.formals)
           (let ()
             ctor-kept ...
             (finish probe outer name
                     (lambda (fwd locals moved fields)
                       (assemble 'name (lambda (fwd ps bs cs mode . fs) (apply sid fwd ps bs cs mode locals moved fs)) fwd 'train '(fname ...) fields))
                     locals-of self (field ...) (acc ...) (mut ...) (args.id ...) (helper ...)
                     ((key formals chk-pair ...) ...) (body ...) (ctor ...))))
         export)]))
