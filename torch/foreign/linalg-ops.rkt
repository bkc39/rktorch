#lang racket/base

(require (only-in racket/contract/base -> ->* ->i)
         (prefix-in g: (only-in "../generated.rkt"
                                bmm
                                einsum
                                linalg-cross
                                linalg-det
                                linalg-inv
                                linalg-solve
                                linalg-svd
                                outer))
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "contracts.rkt" index/c)
         (only-in "math-contracts.rkt"
                  bmm-verdict castable-matrix/c castable-square/c cross-verdict
                  einsum-verdict matrix-batch/c operands-rest/c solve-verdict
                  square/c vector/c)
         (only-in "shape-contracts.rkt" listed)
         (only-in "structs.rkt" tensor?))

(define/contract-out (bmm a b)
  (->i ([a matrix-batch/c] [b matrix-batch/c])
       #:pre/desc (a b) (bmm-verdict a b)
       [result tensor?])
  (g:bmm a b))

(define/contract-out outer (-> vector/c vector/c tensor?) g:outer)

(define/contract-out (linalg-cross a b [dim -1])
  (->i ([a tensor?] [b tensor?])
       ([dim index/c])
       #:pre/desc (a b dim) (cross-verdict a b (supplied-or dim -1))
       [result tensor?])
  (g:linalg-cross a b dim))

(define/contract-out linalg-det (-> square/c tensor?) g:linalg-det)
(define/contract-out linalg-inv (-> castable-square/c tensor?) g:linalg-inv)

(define/contract-out (linalg-solve a b #:left? [left? #t])
  (->i ([a castable-square/c] [b tensor?])
       (#:left? [left? boolean?])
       #:pre/desc (a b left?) (solve-verdict a b (supplied-or left? #t))
       [result tensor?])
  (g:linalg-solve a b left?))

(define/contract-out (linalg-svd a #:full-matrices? [full-matrices? #t])
  (->* [castable-matrix/c] [#:full-matrices? boolean?] (values tensor? tensor? tensor?))
  (g:linalg-svd a full-matrices? #f))

(define/contract-out (einsum equation . operands)
  (->i ([equation string?])
       #:rest [operands operands-rest/c]
       #:pre/desc (equation operands) (einsum-verdict equation operands)
       [result tensor?])
  (g:einsum equation (listed operands) #f))
