#lang racket/base

(require (for-syntax racket/base
                     (only-in "private/layer-syntax.rkt" layer-definition))
         (only-in racket/contract/base
                  -> ->* ->i and/c any/c cons/c contract-out contract? flat-named-contract listof
                  not/c or/c unsupplied-arg?)
         (only-in racket/list check-duplicates remove-duplicates)
         (only-in "../foreign.rkt" tensor?)
         (only-in "../private/contract.rkt"
                  define/checked-out define/contract-out)
         (only-in "buffer.rkt" Buffer?)
         (only-in "parameter.rkt" Parameter?)
         (only-in "private/layer-containers.rkt"
                  Children% Children%-alist Children%? Fn% Parameters% Parameters%?
                  check-names fn-forward)
         (only-in "private/layer-core.rkt"
                  gen:layer layer-buffers layer-mode layer-named-buffers
                  layer-named-children layer-named-parameters layer-parameters
                  layer-rebuild-in layer-set-mode! layer? registry? set-registry-mode!
                  with-mode)
         (only-in "private/layer-fields.rkt" layer-methods-of layer-methods?))

(provide gen:layer
         layer?
         layer-parameters
         layer-named-parameters
         layer-buffers
         layer-named-buffers
         layer-named-children
         layer-mode
         layer-set-mode!
         registry?
         set-registry-mode!
         with-mode
         define-layer)

(define/checked-out mode/c contract?
  (flat-named-contract 'mode/c (or/c 'train 'eval)))

(define/checked-out (training? mode) ;; noqa
  (-> mode/c boolean?)
  (eq? mode 'train))

(define/contract-out (evaluating? mode) ;; noqa
  (-> mode/c boolean?)
  (eq? mode 'eval))

(define/checked-out (layer-rebuild m child tensor)
  (-> layer? (-> string? layer? layer?) (-> tensor? tensor?) layer?)
  (layer-rebuild-in m child tensor))

(module+ checked
  (provide (contract-out [layer? (-> any/c boolean?)])))

;; Depth-first, own params before children's, in declaration order —
;; PyTorch's parameters() order, which seeded-init parity relies on.
(define/contract-out (parameters m) ;; noqa
  (-> layer? (listof tensor?))
  (remove-duplicates (layer-parameters m) eq?))

(define/checked-out (named-parameters m [prefix ""]) ;; noqa
  (->* [layer?] [string?] (listof (cons/c string? tensor?)))
  (remove-duplicates (layer-named-parameters m prefix) eq? #:key cdr))

(define/contract-out (in-parameters m) ;; noqa
  (-> layer? sequence?)
  (make-do-sequence
   (lambda ()
     (values car cdr (parameters m) pair? #f #f))))

(define/contract-out (in-named-parameters m) ;; noqa
  (-> layer? sequence?)
  (make-do-sequence
   (lambda ()
     (values (lambda (entries) (values (caar entries) (cdar entries)))
             cdr
             (named-parameters m)
             pair?
             #f
             #f))))

(define/contract-out (buffers m) ;; noqa
  (-> layer? (listof tensor?))
  (remove-duplicates (layer-buffers m) eq?))

(define/checked-out (named-buffers m [prefix ""]) ;; noqa
  (->* [layer?] [string?] (listof (cons/c string? tensor?)))
  (remove-duplicates (layer-named-buffers m prefix) eq? #:key cdr))

(define/contract-out (children m) ;; noqa
  (-> layer? (listof layer?))
  (map cdr (named-children m)))

(define/contract-out (named-children m) ;; noqa
  (-> layer? (listof (cons/c string? layer?)))
  (remove-duplicates (layer-named-children m) eq? #:key cdr))

(define (as-layer v)
  (if (layer? v) v (procedure->Layer v)))

(define/checked-out step/c contract?
  (flat-named-contract 'step/c (or/c layer? procedure?)))

(define/checked-out child-name/c contract?
  (flat-named-contract 'child-name/c
                       (and/c string? (not/c "") (not/c #rx"[.]"))))

(define/contract-out (procedure->Layer proc
                                       #:parameters [params '()]
                                       #:buffers [bufs '()]
                                       #:children [kids '()])
  (->i ([proc procedure?])
       (#:parameters [params (listof (cons/c child-name/c Parameter?))]
        #:buffers [bufs (listof (cons/c child-name/c Buffer?))]
        #:children [kids (listof (cons/c child-name/c layer?))])
       #:pre (params bufs kids)
       (not (check-duplicates
             (map car (append (if (unsupplied-arg? params) '() params)
                              (if (unsupplied-arg? bufs) '() bufs)
                              (if (unsupplied-arg? kids) '() kids)))))
       [result layer?])
  (check-names 'procedure->Layer
               (Fn% fn-forward params bufs kids 'train proc)))

(define/contract-out Parameters? (-> any/c boolean?) Parameters%?)

(define/checked-out (parameters-by-key entries) ;; noqa
  (-> (listof (cons/c child-name/c Parameter?)) Parameters?)
  (Parameters% entries))

(define/contract-out Children? (-> any/c boolean?) Children%?)

(define/checked-out (children-by-index layers) ;; noqa
  (-> (listof step/c) Children?)
  (Children% (for/list ([m (in-list layers)] [i (in-naturals)])
               (cons (number->string i) (as-layer m)))))

(define/checked-out (children-by-key entries) ;; noqa
  (-> (listof (cons/c child-name/c step/c)) Children?)
  (Children% (for/list ([e (in-list entries)])
               (cons (car e) (as-layer (cdr e))))))

(define/checked-out (in-layers v) ;; noqa
  (-> (or/c Children? layer?) sequence?)
  (in-list (map cdr (if (layer? v) (layer-named-children v) (Children%-alist v)))))

(define/contract-out (child-ref m name) ;; noqa
  (-> layer? string? (or/c layer? #f))
  (define entry (assoc name (layer-named-children m)))
  (and entry (cdr entry)))

(module+ private
  (define/contract-out (layer-method m name) ;; noqa
    (-> layer? symbol? (or/c procedure? #f))
    (and (layer-methods? m) (hash-ref (layer-methods-of m) name #f))))

(define-syntax define-layer layer-definition)
