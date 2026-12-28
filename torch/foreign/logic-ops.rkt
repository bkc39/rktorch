#lang racket/base

(require (only-in racket/base [bitwise-xor base:bitwise-xor])
         (only-in racket/contract/base -> ->i listof or/c)
         (only-in racket/match match)
         (prefix-in g: (only-in "../generated.rkt"
                                all
                                bitwise-xor-scalar
                                bitwise-xor-scalar-tensor
                                bitwise-xor-tensor
                                eq-tensor
                                isclose
                                logical-and
                                logical-not
                                logical-or))
         (only-in "../private/contract.rkt" define/contract-out)
         (only-in "contracts.rkt" same-dtype-verdict tolerance/c xor-verdict)
         (only-in "ops.rkt" tensor-shape)
         (only-in "promoted.rkt" tensor-ref)
         (only-in "structs.rkt" tensor?))

(define logical/c (-> tensor? tensor? tensor?))

(define/contract-out logical-and logical/c g:logical-and)
(define/contract-out logical-or logical/c g:logical-or)
(define/contract-out logical-not (-> tensor? tensor?) g:logical-not)

(define bits/c (or/c tensor? exact-integer?))

(define/contract-out (bitwise-xor . vs)
  (->i ()
       #:rest [vs (listof bits/c)]
       #:pre/desc (vs) (xor-verdict vs)
       [result bits/c])
  (match vs
    [(list (? tensor? a) (? tensor? b)) (g:bitwise-xor-tensor a b)]
    [(list (? tensor? a) b) (g:bitwise-xor-scalar a b)]
    [(list a (? tensor? b)) (g:bitwise-xor-scalar-tensor a b)]
    [_ (apply base:bitwise-xor vs)]))

(define (everywhere? t)
  (tensor-ref (g:all t)))

(define (close a b rtol atol equal-nan?)
  (g:isclose a b (real->double-flonum rtol) (real->double-flonum atol) equal-nan?))

(define/contract-out (isclose a b
                              #:rtol [rtol 1e-5]
                              #:atol [atol 1e-8]
                              #:equal-nan? [equal-nan? #f])
  (->i ([a tensor?] [b tensor?])
       (#:rtol [rtol tolerance/c]
        #:atol [atol tolerance/c]
        #:equal-nan? [equal-nan? boolean?])
       #:pre/desc (a b) (same-dtype-verdict a b)
       [result tensor?])
  (close a b rtol atol equal-nan?))

(define/contract-out (allclose a b
                               #:rtol [rtol 1e-5]
                               #:atol [atol 1e-8]
                               #:equal-nan? [equal-nan? #f])
  (->i ([a tensor?] [b tensor?])
       (#:rtol [rtol tolerance/c]
        #:atol [atol tolerance/c]
        #:equal-nan? [equal-nan? boolean?])
       #:pre/desc (a b) (same-dtype-verdict a b)
       [result boolean?])
  (everywhere? (close a b rtol atol equal-nan?)))

(define/contract-out (equal a b)
  (-> tensor? tensor? boolean?)
  (and (equal? (tensor-shape a) (tensor-shape b))
       (everywhere? (g:eq-tensor a b))))
