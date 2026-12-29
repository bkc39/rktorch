#lang racket/base

(require (for-syntax racket/base (only-in syntax/parse/pre id))
         (only-in racket/base [max base:max] [min base:min])
         (only-in racket/contract/base ->i any any/c or/c)
         (only-in racket/list [argmax base:argmax] [argmin base:argmin])
         (only-in racket/match match*)
         (only-in syntax/parse/define define-syntax-parse-rule)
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
                  kept-dim-verdict nonempty-dim-verdict norm-order/c operand/c operands/c scalar/c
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
       #:pre/desc (dim keepdim?) (kept-dim-verdict (supplied-or dim) (supplied-or keepdim?))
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

(define-syntax-parse-rule (define-spread name:id op:id)
  (define/contract-out (name t [dim #f] #:correction [correction 1] #:keepdim? [keepdim? #f])
    spread/c
    (op t (dim-list dim) (exact->inexact correction) keepdim?)))

(define-spread std g:std-correction)
(define-spread var g:var-correction)

(define extremes/c
  (->i ([t tensor?])
       ([dim dims/c] #:keepdim? [keepdim? boolean?])
       #:pre/desc (t dim) (nonempty-dim-verdict t (supplied-or dim))
       [result tensor?]))

(define-syntax-parse-rule (define-extremes name:id op:id)
  (define/contract-out (name t [dim #f] #:keepdim? [keepdim? #f])
    extremes/c
    (op t (or (dim-list dim) '()) keepdim?)))

(define-extremes amax g:amax)
(define-extremes amin g:amin)

(define predicate/c
  (->i ([t tensor?])
       ([dim dims/c] #:keepdim? [keepdim? boolean?])
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?]))

(define-syntax-parse-rule (define-predicate name:id whole:id along:id)
  (define/contract-out (name t [dim #f] #:keepdim? [keepdim? #f])
    predicate/c
    (if (or dim keepdim?)
        (along t (dim-list dim) keepdim?)
        (whole t))))

(define-predicate all g:all g:all-dims)
(define-predicate tensor-any g:any g:any-dims)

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

(define-syntax-parse-rule (define-extremum-index name:id op:id plain:id)
  (define/contract-out (name v [dim #f] #:keepdim? [keepdim? #f])
    extremum-index/c
    (if (tensor? v)
        (op v dim keepdim?)
        (plain v dim))))

(define-extremum-index argmax g:argmax base:argmax)
(define-extremum-index argmin g:argmin base:argmin)

(define extremum/c
  (->i ([v operand/c])
       (#:keepdim? [keepdim? boolean?])
       #:rest [rest operands/c]
       #:pre/desc (v keepdim? rest) (extremum-verdict v (supplied-or keepdim?) rest)
       any))

(define-syntax-parse-rule (define-extremum name:id whole:id along:id elementwise:id plain:id)
  (define/contract-out (name v #:keepdim? [keepdim? #f] . rest)
    extremum/c
    (match* (v rest)
      [((? tensor?) '()) (whole v)]
      [((? tensor?) (list (? tensor? other))) (elementwise v other)]
      [((? tensor?) (list dim)) (along v dim keepdim?)]
      [(_ _) (apply plain v rest)])))

(define-extremum max g:max-tensor g:max-dim g:maximum base:max)
(define-extremum min g:min-tensor g:min-dim g:minimum base:min)

(define (norm/c order/c)
  (->i ([t tensor?])
       ([order order/c]
        [dim dims/c]
        #:keepdim? [keepdim? boolean?]
        #:dtype [dtype maybe-dtype/c])
       #:pre/desc (t) (float-verdict t #f)
       #:pre/desc (t dtype) (float-verdict t (supplied-or dtype))
       #:pre/desc (t dim) (dim-verdict t (supplied-or dim))
       [result tensor?]))

(define/contract-out (norm t [p 'fro] [dim #f] #:keepdim? [keepdim? #f] #:dtype [dtype #f])
  (norm/c norm-order/c)
  (g:linalg-vector-norm t (if (eq? p 'fro) 2 p) (dim-list dim) keepdim? dtype))

(define/contract-out (linalg-vector-norm t [ord 2] [dim #f]
                                         #:keepdim? [keepdim? #f]
                                         #:dtype [dtype #f])
  (norm/c scalar/c)
  (g:linalg-vector-norm t ord (dim-list dim) keepdim? dtype))
