#lang racket/base

(require (only-in racket/base
                  [asin base:asin]
                  [floor base:floor]
                  [remainder base:remainder]
                  [round base:round])
         (only-in racket/contract/base -> ->i or/c)
         (prefix-in g: (only-in "../generated.rkt"
                                asin-tensor
                                ceil
                                floor-tensor
                                isfinite
                                isinf
                                isnan
                                log1p
                                remainder-scalar
                                remainder-scalar-tensor
                                remainder-tensor
                                round-decimals
                                round-tensor
                                sign))
         (only-in "../private/contract.rkt" define/contract-out supplied-or)
         (only-in "contracts.rkt"
                  decimals-verdict index/c operand/c remainder-verdict unary-numeric/c unary-real/c)
         (only-in "structs.rkt" tensor?))

(define elementwise/c (-> tensor? tensor?))

(define/contract-out (floor x)
  unary-real/c
  (if (tensor? x) (g:floor-tensor x) (base:floor x)))

(define/contract-out ceil elementwise/c g:ceil)

(define/contract-out (round x #:decimals [decimals #f])
  (->i ([x operand/c])
       (#:decimals [decimals (or/c #f index/c)])
       #:pre/desc (x decimals) (decimals-verdict x (supplied-or decimals))
       [result (x) (if (tensor? x) tensor? real?)])
  (cond
    [decimals (g:round-decimals x decimals)]
    [(tensor? x) (g:round-tensor x)]
    [else (base:round x)]))

(define/contract-out sign elementwise/c g:sign)

(define/contract-out (asin x)
  unary-numeric/c
  (if (tensor? x) (g:asin-tensor x) (base:asin x)))

(define/contract-out log1p elementwise/c g:log1p)
(define/contract-out isnan elementwise/c g:isnan)
(define/contract-out isinf elementwise/c g:isinf)
(define/contract-out isfinite elementwise/c g:isfinite)

(define/contract-out (remainder a b)
  (->i ([a operand/c] [b operand/c])
       #:pre/desc (a b) (remainder-verdict a b)
       [result (a b) (if (or (tensor? a) (tensor? b)) tensor? integer?)])
  (cond
    [(and (tensor? a) (tensor? b)) (g:remainder-tensor a b)]
    [(tensor? a) (g:remainder-scalar a b)]
    [(tensor? b) (g:remainder-scalar-tensor a b)]
    [else (base:remainder a b)]))
