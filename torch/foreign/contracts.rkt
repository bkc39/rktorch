#lang racket/base

(require (only-in racket/contract/base
                  ->
                  ->i
                  any/c
                  case->
                  flat-named-contract
                  list/c
                  listof
                  none/c
                  or/c
                  unsupplied-arg?
                  vectorof)
         (only-in "ops.rkt" tensor-dtype tensor-shape)
         (only-in "slice.rkt" slice-end slice-start slice-step slice?)
         (only-in "structs.rkt" tensor?))

(provide attention-input/c
         bool-tensor/c
         feature-batch/c
         image-batch/c
         rgb-image-batch/c
         index-spec/c
         index/c
         index-vector/c
         int64-tensor/c
         gather-index/c
         same-rank-index/c
         same-rank?
         take-index/c
         scalar/c
         tensor-or-scalar/c
         tensors/c
         pool-size/c
         pos-size-1d/c
         nonneg-size-1d/c
         pos-size/c
         nonneg-size/c
         binary-arith/c
         unary-numeric/c
         unary-real/c
         log/c
         reduce-or-variadic/c
         argmax/c
         compare/c
         extremum/c
         flatten/c)

(define (slice-spec? x)
  (define (bound? b) (or (not b) (exact-integer? b)))
  (and (slice? x)
       (bound? (slice-start x))
       (bound? (slice-end x))
       (exact-integer? (slice-step x))))

(define (dtype-tensor? x dtype)
  (and (tensor? x) (eq? (tensor-dtype x) dtype)))

(define bool-tensor/c
  (flat-named-contract 'bool-tensor (lambda (x) (dtype-tensor? x 'bool))))

(define (int64-tensor? x)
  (dtype-tensor? x 'int64))

(define int64-tensor/c (flat-named-contract 'int64-tensor int64-tensor?))

(define image-batch/c
  (flat-named-contract 'image-batch
                       (lambda (x) (and (tensor? x) (= 4 (length (tensor-shape x)))))))

(define rgb-image-batch/c
  (flat-named-contract 'rgb-image-batch
                       (lambda (x)
                         (cond
                           [(tensor? x)
                            (define shape (tensor-shape x))
                            (and (= 4 (length shape)) (= 3 (cadr shape)))]
                           [else #f]))))

(define attention-input/c
  (flat-named-contract 'attention-input
                       (lambda (x)
                         (and (tensor? x) (<= 2 (length (tensor-shape x)))))))

(define feature-batch/c
  (flat-named-contract 'feature-batch
                       (lambda (x)
                         (and (tensor? x)
                              (memv (length (tensor-shape x)) '(2 3))
                              #t))))

(define take-index/c
  (or/c int64-tensor/c (listof exact-integer?) (vectorof exact-integer?)))

(define (same-rank? t x)
  (= (length (tensor-shape x)) (length (tensor-shape t))))

(define (same-rank-index/c t)
  (flat-named-contract
   'int64-index-of-matching-rank
   (lambda (x) (and (int64-tensor? x) (same-rank? t x)))))

;; ATen skips the extent check for an empty index
(define (gather-index/c t dim)
  (flat-named-contract
   'int64-index-within-input-shape
   (lambda (x)
     (define td (tensor-shape t))
     (define rank (length td))
     (define g (if (negative? dim) (+ dim rank) dim))
     (define (within? xd)
       (and (= (length xd) rank)
            (or (zero? (apply * xd))
                (for/and ([xi (in-list xd)] [ti (in-list td)] [i (in-naturals)])
                  (or (= i g) (<= xi ti))))))
     (and (int64-tensor? x) (within? (tensor-shape x))))))

(define index-vector/c
  (flat-named-contract
   'int64-index-vector
   (lambda (x) (and (int64-tensor? x) (< (length (tensor-shape x)) 2)))))

(define (index-tensor-spec? x)
  (and (tensor? x)
       (pair? (tensor-shape x))
       (or (eq? (tensor-dtype x) 'bool)
           (and (eq? (tensor-dtype x) 'int64)
                (= 1 (length (tensor-shape x)))))))

(define index-spec/c
  (or/c exact-integer? slice-spec? index-tensor-spec? #f '...
        (listof exact-integer?) (vectorof exact-integer?)))

;; -1 means "infer this dimension"
(define index/c exact-integer?)

(define smallest-int64 (- (expt 2 63)))
(define largest-int64 (sub1 (expt 2 63)))

(define scalar/c
  (flat-named-contract
   'int64-or-inexact-real
   (lambda (x)
     (and (real? x)
          (or (not (exact-integer? x)) (<= smallest-int64 x largest-int64))))))

(define tensor-or-scalar/c (or/c tensor? scalar/c))

(define tensors/c (listof tensor?))

(define reals/c (listof real?))

(define binary-arith/c
  (->i ([a tensor-or-scalar/c]
        [b (a) (if (tensor? a) tensor-or-scalar/c tensor?)])
       [result tensor?]))

(define unary-numeric/c
  (->i ([v (or/c tensor? number?)])
       [result (v) (if (tensor? v) tensor? number?)]))

(define unary-real/c
  (->i ([v (or/c tensor? real?)])
       [result (v) (if (tensor? v) tensor? real?)]))

(define log/c
  (->i ([v (or/c tensor? number?)])
       ([base (v) (if (tensor? v) none/c number?)])
       [result (v) (if (tensor? v) tensor? number?)]))

(define reduce-or-variadic/c
  (->i ([v (or/c tensor? real?)])
       #:rest [rest (v) (if (tensor? v) null? reals/c)]
       [result (v) (if (tensor? v) tensor? real?)]))

(define argmax/c
  (->i ([v (or/c tensor? procedure?)])
       ([dim (v) (if (tensor? v) index/c list?)]
        #:keepdim [keepdim (v) (if (tensor? v) boolean? none/c)])
       #:pre/name (v dim) "a list argument is required with a procedure"
       (or (tensor? v) (not (unsupplied-arg? dim)))
       [result any/c]))

(define pool-size/c (or/c index/c (list/c index/c index/c)))

(define pos-size-1d/c
  (or/c exact-positive-integer? (list/c exact-positive-integer?)))

(define nonneg-size-1d/c
  (or/c exact-nonnegative-integer? (list/c exact-nonnegative-integer?)))

(define pos-size/c
  (or/c exact-positive-integer?
        (list/c exact-positive-integer? exact-positive-integer?)))
(define nonneg-size/c
  (or/c exact-nonnegative-integer?
        (list/c exact-nonnegative-integer? exact-nonnegative-integer?)))

(define compare/c (-> tensor? tensor-or-scalar/c tensor?))
(define extremum/c (-> tensor? tensor? tensor?))

(define flatten/c
  (->i ([v any/c])
       ([start (v) (if (tensor? v) index/c none/c)]
        [end (v) (if (tensor? v) index/c none/c)])
       [result any/c]))
