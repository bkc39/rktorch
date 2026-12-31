#lang racket/base

(require (only-in racket/base [expand base:expand])
         (only-in racket/contract/base -> ->* ->i any any/c or/c)
         (only-in racket/match match*)
         (prefix-in g: (only-in "../generated.rkt"
                                broadcast-to chunk clone diag meshgrid-indexing one-hot
                                repeat-interleave-self-int repeat-interleave-self-tensor
                                split-tensor split-with-sizes tile unbind-int unique2))
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "contracts.rkt" index/c int64-tensor/c positive-size/c tensors/c)
         (only-in "shape-contracts.rkt"
                  divide-verdict expand-verdict extents-rest/c grid-verdict listed
                  one-hot-verdict repeat-verdict repeats-verdict repeats/c shape-rest/c sizes/c
                  split-size/c split-verdict tensors-rest/c vector-or-matrix/c)
         (only-in "structs.rkt" tensor?))

(define/contract-out (diag t [diagonal 0]) ;; noqa
  (->* [vector-or-matrix/c] [index/c] tensor?)
  (g:diag t diagonal))

(define/contract-out (clone t) (-> tensor? tensor?) ;; noqa
  (g:clone t #f))

(define (pieces t size-or-sizes dim)
  (if (list? size-or-sizes)
      (g:split-with-sizes t size-or-sizes dim)
      (g:split-tensor t size-or-sizes dim)))

(define (splitting/c sizes/c)
  (->i ([t tensor?] [sizes sizes/c])
       ([dim index/c])
       #:pre/desc (t sizes dim) (split-verdict t sizes (supplied-or dim 0))
       [result tensors/c]))

(define/contract-out (split t size-or-sizes [dim 0]) ;; noqa
  (splitting/c split-size/c)
  (pieces t size-or-sizes dim))

(define/contract-out (split-with-sizes t sizes [dim 0]) ;; noqa
  (splitting/c sizes/c)
  (pieces t sizes dim))

(define/contract-out (chunk t chunks [dim 0]) ;; noqa
  (->i ([t tensor?] [chunks positive-size/c])
       ([dim index/c])
       #:pre/desc (t dim) (divide-verdict t (supplied-or dim 0))
       [result tensors/c])
  (g:chunk t chunks dim))

(define/contract-out (unbind t [dim 0]) ;; noqa
  (->i ([t tensor?])
       ([dim index/c])
       #:pre/desc (t dim) (divide-verdict t (supplied-or dim 0))
       [result tensors/c])
  (g:unbind-int t dim))

(define/contract-out (repeat-interleave t repeats [dim #f]) ;; noqa
  (->i ([t tensor?] [repeats repeats/c])
       ([dim (or/c #f index/c)])
       #:pre/desc (t repeats dim) (repeats-verdict t repeats (supplied-or dim))
       [result tensor?])
  (if (tensor? repeats)
      (g:repeat-interleave-self-tensor t repeats dim #f)
      (g:repeat-interleave-self-int t repeats dim #f)))

(define/contract-out (repeat t . counts) ;; noqa
  (->i ([t tensor?])
       #:rest [counts shape-rest/c]
       #:pre/desc (t counts) (repeat-verdict t (listed counts))
       [result tensor?])
  (g:tile t (listed counts)))

(define/contract-out (expand v . sizes) ;; noqa
  (->i ([v any/c])
       #:rest [sizes (v) (if (tensor? v) extents-rest/c list?)]
       #:pre/desc (v sizes) (or (not (tensor? v)) (expand-verdict v (listed sizes)))
       [result any/c])
  (if (tensor? v)
      (g:broadcast-to v (listed sizes))
      (apply base:expand v sizes)))

(define/contract-out (meshgrid #:indexing [indexing 'ij] . ts) ;; noqa
  (->i ()
       (#:indexing [indexing (or/c 'ij 'xy)])
       #:rest [ts tensors-rest/c]
       #:pre/desc (ts) (grid-verdict (listed ts))
       [result tensors/c])
  (g:meshgrid-indexing (listed ts) (symbol->string indexing)))

(define/contract-out (one-hot t [num-classes -1]) ;; noqa
  (->i ([t int64-tensor/c])
       ([num-classes (or/c -1 positive-size/c)])
       #:pre/desc (t num-classes) (one-hot-verdict t (supplied-or num-classes -1))
       [result tensor?])
  (g:one-hot t num-classes))

(define/contract-out (unique t #:return-inverse? [inverse? #f] #:return-counts? [counts? #f]) ;; noqa
  (->* [tensor?] [#:return-inverse? boolean? #:return-counts? boolean?] any)
  (define-values (entries inverse counts) (g:unique2 t #t inverse? counts?))
  (match* (inverse? counts?)
    [(#t #t) (values entries inverse counts)]
    [(#t #f) (values entries inverse)]
    [(#f #t) (values entries counts)]
    [(#f #f) entries]))
