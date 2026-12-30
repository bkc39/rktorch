#lang racket/base

(require (for-template racket/base
                       (only-in racket/contract/base -> any contract)
                       (only-in "layer-core.rkt" layer-mode)
                       (only-in "layer-fields.rkt" check-entry-arity entry-procedure))
         ;; whole-module on purpose: the expansion needs bindings
         ;; only-in would strip
         syntax/parse/pre
         (only-in "../../private/definer.rkt" entry-formals))

(provide entry
         with-mode-transformer)

(define ((with-mode-transformer self-id) stx)
  (syntax-parse stx
    [(_ id:id body:expr ...+)
     #`(let ([id (layer-mode #,self-id)]) body ...)]
    [(_ body:expr ...+)
     #`(let ([#,(datum->syntax stx 'mode) (layer-mode #,self-id)])
         body ...)]))

(define-syntax-class (entry in-scope)
  #:attributes ((checker-def 1) proc)
  (pattern (hidden:nat who:id (~var f (entry-formals "entry")) body:expr ...+)
    #:with ([checked ctc] ...)
    (for/list ([i (in-list (attribute f.id))] [c (in-list (attribute f.ctc))] #:when c)
      (list i c))
    #:with (checker ...) (generate-temporaries #'(checked ...))
    #:with (checker-def ...)
    #'((define checker
         (contract (-> ctc any) values 'who 'caller 'who (quote-syntax who)))
       ...)
    #:with lam
    (syntax-property
     #'(lambda (f.id ... f.kw-decl ... . (~? f.restarg ()))
         (let ([checked (checker checked)] ...) body ...))
     'inferred-name (syntax-e #'who))
    #:with proc
    #`(entry-procedure
       (lambda (self kws kw-args inputs)
         (check-entry-arity 'who #,(length (attribute f.id)) #,(and (attribute f.restarg) #t)
                            hidden inputs)
         #,(in-scope #'self #'inputs #'(keyword-apply lam kws kw-args inputs))))))
