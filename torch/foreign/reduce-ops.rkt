#lang racket/base

(require (only-in racket/base [max base:max] [min base:min])
         (only-in racket/contract/base ->i any any/c or/c)
         (only-in racket/list [argmax base:argmax] [argmin base:argmin])
         (only-in racket/match match*)
         (prefix-in g: (only-in "../generated.rkt"
                                all all-dims
                                amax amin
                                any any-dims
                                argmax argmin
                                cumsum
                                linalg-vector-norm
                                logsumexp
                                max-dim max-tensor maximum
                                mean mean-dim
                                min-dim min-tensor minimum
                                prod prod-dim-int
                                std-correction
                                sum sum-dim-intlist
                                var-correction))
         (only-in "../private/contract.rkt"
                  define/checked-out define/contract-out supplied-or)
         (only-in "contracts.rkt"
                  dim-verdict dims/c extremum-verdict float-verdict index-verdict index/c
                  nonempty-dim-verdict norm-order/c operand/c operands/c scalar/c
                  some-dims/c)
         (only-in "ops.rkt" dtype/c)
         (only-in "structs.rkt" tensor?))

(define maybe-dtype/c (or/c #f dtype/c))
(define maybe-index/c (or/c #f index/c))

(define (dim-list dim)
  (if (exact-integer? dim) (list dim) dim))

(define ((reduction whole along) t dim keepdim? dtype)
  (if (or dim keepdim?)
      (along t (dim-list dim) keepdim? dtype)
      (whole t dtype)))

(define sum-over (reduction g:sum g:sum-dim-intlist))
(define mean-over (reduction g:mean g:mean-dim))

(define/checked-out (sum t [dim #f] #:keepdim? [keepdim? #f] #:dtype [dtype #f])
  (->i ([t tensor?])
       ([dim dims/c] #:keepdim? [keepdim? boolean?] #:dtype [dtype maybe-dtype/c])
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?])
  (sum-over t dim keepdim? dtype))

(define/contract-out (mean t [dim #f] #:keepdim? [keepdim? #f] #:dtype [dtype #f])
  (->i ([t tensor?])
       ([dim dims/c] #:keepdim? [keepdim? boolean?] #:dtype [dtype maybe-dtype/c])
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       #:pre/desc (t dtype) (float-verdict t (supplied-or dtype))
       [result tensor?])
  (mean-over t dim keepdim? dtype))

(define/contract-out (prod t [dim #f] #:keepdim? [keepdim? #f] #:dtype [dtype #f])
  (->i ([t tensor?])
       ([dim maybe-index/c] #:keepdim? [keepdim? boolean?] #:dtype [dtype maybe-dtype/c])
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       #:pre/desc (dim keepdim?)
       (or (and (supplied-or dim) #t)
           (not (supplied-or keepdim?))
           "#:keepdim? needs a dim")
       [result tensor?])
  (if dim
      (g:prod-dim-int t dim keepdim? dtype)
      (g:prod t dtype)))

(define spread/c
  (->i ([t tensor?])
       ([dim dims/c] #:correction [correction real?] #:keepdim? [keepdim? boolean?])
       #:pre/desc (t) (float-verdict t #f)
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?]))

(define/contract-out (std t [dim #f] #:correction [correction 1] #:keepdim? [keepdim? #f])
  spread/c
  (g:std-correction t (dim-list dim) (exact->inexact correction) keepdim?))

(define/contract-out (var t [dim #f] #:correction [correction 1] #:keepdim? [keepdim? #f])
  spread/c
  (g:var-correction t (dim-list dim) (exact->inexact correction) keepdim?))

(define extremes/c
  (->i ([t tensor?])
       ([dim dims/c] #:keepdim? [keepdim? boolean?])
       #:pre/desc (t dim) (nonempty-dim-verdict t (supplied-or dim))
       [result tensor?]))

(define/contract-out (amax t [dim #f] #:keepdim? [keepdim? #f])
  extremes/c
  (g:amax t (or (dim-list dim) '()) keepdim?))

(define/contract-out (amin t [dim #f] #:keepdim? [keepdim? #f])
  extremes/c
  (g:amin t (or (dim-list dim) '()) keepdim?))

(define predicate/c
  (->i ([t tensor?])
       ([dim dims/c] #:keepdim? [keepdim? boolean?])
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?]))

(define/contract-out (all t [dim #f] #:keepdim? [keepdim? #f])
  predicate/c
  (if (or dim keepdim?)
      (g:all-dims t (dim-list dim) keepdim?)
      (g:all t)))

(define/contract-out (tensor-any t [dim #f] #:keepdim? [keepdim? #f])
  predicate/c
  (if (or dim keepdim?)
      (g:any-dims t (dim-list dim) keepdim?)
      (g:any t)))

(define/contract-out (logsumexp t dim #:keepdim? [keepdim? #f])
  (->i ([t tensor?] [dim some-dims/c])
       (#:keepdim? [keepdim? boolean?])
       #:pre/desc (t dim) (dim-verdict t dim)
       [result tensor?])
  (g:logsumexp t (dim-list dim) keepdim?))

(define/contract-out (cumsum t dim #:dtype [dtype #f])
  (->i ([t tensor?] [dim index/c])
       (#:dtype [dtype maybe-dtype/c])
       #:pre/desc (t dim) (dim-verdict t dim)
       [result tensor?])
  (g:cumsum t dim dtype))

(define extremum-index/c
  (->i ([v (or/c tensor? procedure?)])
       ([dim (or/c #f index/c list?)] #:keepdim? [keepdim? boolean?])
       #:pre/desc (v dim keepdim?)
       (index-verdict v (supplied-or dim) (supplied-or keepdim?))
       [result any/c]))

(define/contract-out (argmax v [dim #f] #:keepdim? [keepdim? #f])
  extremum-index/c
  (if (tensor? v)
      (g:argmax v dim keepdim?)
      (base:argmax v dim)))

(define/contract-out (argmin v [dim #f] #:keepdim? [keepdim? #f])
  extremum-index/c
  (if (tensor? v)
      (g:argmin v dim keepdim?)
      (base:argmin v dim)))

(define extremum/c
  (->i ([v operand/c])
       (#:keepdim? [keepdim? boolean?])
       #:rest [rest operands/c]
       #:pre/desc (v keepdim? rest) (extremum-verdict v (supplied-or keepdim?) rest)
       any))

(define ((extremum whole along elementwise plain) v keepdim? rest)
  (match* (v rest)
    [((? tensor?) '()) (whole v)]
    [((? tensor?) (list (? tensor? other))) (elementwise v other)]
    [((? tensor?) (list dim)) (along v dim keepdim?)]
    [(_ _) (apply plain v rest)]))

(define largest (extremum g:max-tensor g:max-dim g:maximum base:max))
(define smallest (extremum g:min-tensor g:min-dim g:minimum base:min))

(define/contract-out (max v #:keepdim? [keepdim? #f] . rest)
  extremum/c
  (largest v keepdim? rest))

(define/contract-out (min v #:keepdim? [keepdim? #f] . rest)
  extremum/c
  (smallest v keepdim? rest))

(define/contract-out (norm t [p 'fro] [dim #f] #:keepdim? [keepdim? #f] #:dtype [dtype #f])
  (->i ([t tensor?])
       ([p norm-order/c]
        [dim dims/c]
        #:keepdim? [keepdim? boolean?]
        #:dtype [dtype maybe-dtype/c])
       #:pre/desc (t) (float-verdict t #f)
       #:pre/desc (t dtype) (float-verdict t (supplied-or dtype))
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?])
  (g:linalg-vector-norm t (if (eq? p 'fro) 2 p) (dim-list dim) keepdim? dtype))

(define/contract-out (linalg-vector-norm t [ord 2] [dim #f]
                                         #:keepdim? [keepdim? #f]
                                         #:dtype [dtype #f])
  (->i ([t tensor?])
       ([ord scalar/c]
        [dim dims/c]
        #:keepdim? [keepdim? boolean?]
        #:dtype [dtype maybe-dtype/c])
       #:pre/desc (t) (float-verdict t #f)
       #:pre/desc (t dtype) (float-verdict t (supplied-or dtype))
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?])
  (g:linalg-vector-norm t ord (dim-list dim) keepdim? dtype))
