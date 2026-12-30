#lang racket/base

(require (only-in racket/contract/base
                  -> any/c case-> contract-out flat-named-contract or/c)
         (only-in "../private/contract.rkt" define/checked-out)
         (only-in "raw/scalar.rkt" int64?))

(provide slice? slice-start slice-end slice-step)

(struct slice (start end step) #:transparent)

(module+ checked
  (provide (contract-out [slice? (-> any/c boolean?)])))

(module+ unchecked
  (provide slice?))

(define position/c (flat-named-contract 'int64 int64?))
(define bound/c (or/c #f position/c))

(define/checked-out :: ;; noqa
  (case-> (-> slice?)
          (-> bound/c slice?)
          (-> bound/c bound/c slice?)
          (-> bound/c bound/c position/c slice?))
  (case-lambda
    [() (slice #f #f 1)]
    [(end) (slice #f end 1)]
    [(start end) (slice start end 1)]
    [(start end step) (slice start end step)]))
