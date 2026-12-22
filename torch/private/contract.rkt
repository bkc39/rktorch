#lang racket/base

(require (for-syntax racket/base
                     ;; whole-module require on purpose
                     syntax/parse/pre)
         (only-in racket/contract/base
                  contract-name contract-out get/build-late-neg-projection unsupplied-arg?)
         (only-in racket/contract/combinator contract-first-order make-contract)
         (only-in racket/match match)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide defaulting/c
         define/contract-out
         define/checked-out
         supplied-or)

(begin-for-syntax
  (define (header-base h)
    (syntax-parse h
      [n:id #'n]
      [(inner . _) (header-base #'inner)]))

  (define (module-level! stx) ;; noqa
    (unless (memq (syntax-local-context) '(module module-begin))
      (raise-syntax-error #f
                          (string-append
                           "only allowed at module level, since it expands to a"
                           " `provide`; an unexported definition needs no"
                           " contract boundary")
                          stx)))

  (define-splicing-syntax-class contracted-definition ;; noqa
    #:attributes (name contract definition)
    (pattern (~seq name:id contract:expr value:expr)
      #:with definition #'(define name value))
    (pattern (~seq (~and header (_ . _)) contract:expr body:expr ...+)
      #:with name (header-base #'header)
      #:with definition #'(define header body ...)))) ;; noqa

(define-syntax-parse-rule (define/contract-out d:contracted-definition) ;; noqa
  #:do [(module-level! this-syntax)]
  (begin
    d.definition
    (provide (contract-out [d.name d.contract]))
    (module+ unchecked (provide d.name))))

(define-syntax-parse-rule (define/checked-out d:contracted-definition) ;; noqa
  #:do [(module-level! this-syntax)]
  (begin
    d.definition
    (provide d.name)
    (module+ checked (provide (contract-out [d.name d.contract])))
    (module+ unchecked (provide d.name))))

(define (supplied-or v [default #f])
  (if (unsupplied-arg? v) default v))

(define (defaulting/c ctc kw default)
  (define project (get/build-late-neg-projection ctc))
  (make-contract
   #:name (contract-name ctc)
   #:first-order (contract-first-order ctc)
   #:late-neg-projection
   (lambda (blame)
     (define checked (project blame))
     (lambda (f neg-party)
       (define g (checked f neg-party))
       (define-values (required allowed) (procedure-keywords g))
       (when (and allowed (not (memq kw allowed)))
         (raise-arguments-error 'defaulting/c "the contract does not take the keyword"
                                "keyword" kw
                                "contract" (contract-name ctc)))
       (procedure-reduce-keyword-arity-mask
        (make-keyword-procedure
         (lambda (kws vals . positional)
           (match (sort (if (memq kw kws)
                            (map cons kws vals)
                            (cons (cons kw default) (map cons kws vals)))
                        keyword<? #:key car)
             [(list (cons kws* vals*) ...) (keyword-apply g kws* vals* positional)])))
        (procedure-arity-mask g) required allowed (object-name f))))))
