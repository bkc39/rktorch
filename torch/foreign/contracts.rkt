#lang racket/base

(require (only-in racket/contract/base
                  ->
                  ->i
                  any/c
                  case->
                  flat-named-contract
                  list/c
                  listof
                  non-empty-listof
                  none/c
                  or/c
                  vectorof)
         (only-in racket/list check-duplicates)
         (only-in racket/match match match* match-define)
         (only-in racket/math sgn)
         (only-in "fill-rule.rkt" fill-verdict integer-range-text)
         (only-in "ops.rkt" float-dtype-max index/c size/c tensor-dtype tensor-shape)
         (only-in "raw/scalar.rkt" int64? int64-or-other-real?)
         (only-in "raw/tensor.rkt" integer-dtype?)
         (only-in "slice.rkt" slice-end slice-start slice-step slice?)
         (only-in "structs.rkt" tensor?))

(provide attention-input/c
         bool-tensor/c
         feature-batch/c
         image-batch/c
         image/c
         rgb-image-batch/c
         index-spec/c
         index/c
         dims/c
         some-dims/c
         dim-verdict
         nonempty-dim-verdict
         extremum-verdict
         index-verdict
         lengths-along
         kept-dim-verdict
         float-verdict
         from-the-front
         decimals-verdict
         remainder-verdict
         same-dtype-verdict
         xor-verdict
         tolerance/c
         fillable/c
         fill-operand/c
         fill-operand-verdict
         gradient-verdict
         range-verdict
         receiver-verdict
         norm-order/c
         operand/c
         operands/c
         index-vector/c
         int64-tensor/c
         int64-vector/c
         index-tensor/c
         gather-index/c
         same-rank?
         lengths-of
         take-index/c
         scalar/c
         tensor-or-scalar/c
         tensors/c
         pool-size/c
         pos-size-1d/c
         nonneg-size-1d/c
         pos-size/c
         nonneg-size/c
         positive-size/c
         positive-size?
         binary-arith/c
         unary-numeric/c
         unary-real/c
         log/c
         compare/c
         extremum/c
         flatten/c)

(define (slice-spec? x)
  (define (bound? b) (or (not b) (int64? b)))
  (and (slice? x)
       (bound? (slice-start x))
       (bound? (slice-end x))
       (int64? (slice-step x))))

(define (dtype-tensor? x dtype)
  (and (tensor? x) (eq? (tensor-dtype x) dtype)))

(define bool-tensor/c
  (flat-named-contract 'bool-tensor (lambda (x) (dtype-tensor? x 'bool))))

(define (int64-tensor? x)
  (dtype-tensor? x 'int64))

(define int64-tensor/c (flat-named-contract 'int64-tensor int64-tensor?))

(define (index-tensor? x)
  (and (tensor? x) (memq (tensor-dtype x) '(int64 int32)) #t))

(define index-tensor/c (flat-named-contract 'int64-or-int32-tensor index-tensor?))

(define image-batch/c
  (flat-named-contract 'image-batch
                       (lambda (x) (and (tensor? x) (= 4 (length (tensor-shape x)))))))

(define image/c
  (flat-named-contract 'image-or-image-batch
                       (lambda (x)
                         (and (tensor? x)
                              (memv (length (tensor-shape x)) '(3 4))
                              #t))))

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

(define (positive-size? n)
  (and (int64? n) (positive? n)))

(define positive-size/c (flat-named-contract 'positive-size positive-size?))

(define take-index/c
  (or/c int64-tensor/c (listof index/c) (vectorof index/c)))

(define (same-rank? t x)
  (= (length (tensor-shape x)) (length (tensor-shape t))))

;; ATen counts a tensor without dimensions as a vector of one
(define (lengths-of t)
  (match (tensor-shape t)
    ['() '(1)]
    [shape shape]))

;; ATen skips the extent check for an empty index
(define (gather-index/c t dim)
  (flat-named-contract
   'index-within-input-shape
   (lambda (x)
     (define td (lengths-of t))
     (define rank (length td))
     (define g (from-the-front dim rank))
     (define (within? xd)
       (or (memv 0 xd)
           (and (= (length xd) rank)
                (for/and ([xi (in-list xd)] [ti (in-list td)] [i (in-naturals)])
                  (or (= i g) (<= xi ti))))))
     (and (index-tensor? x) (within? (lengths-of x)) #t))))

(define (vector-shaped? t)
  (< (length (tensor-shape t)) 2))

(define index-vector/c
  (flat-named-contract 'int64-or-int32-index-vector
                       (lambda (x) (and (index-tensor? x) (vector-shaped? x)))))

(define int64-vector/c
  (flat-named-contract 'int64-index-vector
                       (lambda (x) (and (int64-tensor? x) (vector-shaped? x)))))

(define (mask-spec? x)
  (and (dtype-tensor? x 'bool) (pair? (tensor-shape x))))

(define index-spec/c
  (or/c index/c slice-spec? index-tensor? mask-spec? #f '...
        (listof index/c) (vectorof index/c)))

(define scalar/c
  (flat-named-contract 'int64-or-other-real int64-or-other-real?))

(define tensor-or-scalar/c (or/c tensor? scalar/c))

(define tensors/c (listof tensor?))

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

(define dims/c (or/c #f index/c (listof index/c)))
(define some-dims/c (or/c index/c (non-empty-listof index/c)))

(define norm-order/c
  (flat-named-contract 'norm-order
                       (lambda (x) (or (eq? x 'fro) (int64-or-other-real? x)))))

(define operand/c (or/c tensor? real?))
(define operands/c (listof operand/c))

(define (dim-count shape)
  (max 1 (length shape)))

(define (from-the-front dim rank)
  (if (negative? dim) (+ dim rank) dim))

(define (axes shape dim)
  (define rank (dim-count shape))
  (map (lambda (d) (from-the-front d rank)) (if (list? dim) dim (list dim))))

(define (lengths-along shape dim)
  (match shape
    ['() '()]
    [_ (map (lambda (axis) (list-ref shape axis)) (axes shape dim))]))

(define (dim-verdict t dim)
  (define shape (if (memv dim '(#f ())) '() (tensor-shape t)))
  (define rank (dim-count shape))
  (define positions (axes shape (or dim '())))
  (define twice (check-duplicates positions eqv?))
  (cond
    [(not (andmap (lambda (axis) (< -1 axis rank)) positions))
     (format "a dim must be from ~a to ~a for the shape ~s" (- rank) (sub1 rank) shape)]
    [twice (format "dim ~a is given twice" twice)]
    [else #t]))

(define (kept-dim-verdict dim keepdim?)
  (if (and keepdim? (not dim)) "#:keepdim? needs a dim" #t))

(define (nonempty-dim-verdict t dim)
  (match (dim-verdict t dim)
    [(? string? refusal) refusal]
    [_
     (define shape (tensor-shape t))
     (define reduced
       (match dim
         [(or #f '()) shape]
         [_ (lengths-along shape dim)]))
     (or (not (memv 0 reduced))
         (format "the shape ~s has no elements to choose from there" shape))]))

(define (extremum-verdict v keepdim? rest)
  (match* (v rest)
    [((? tensor?) (list (? exact-integer? dim))) (nonempty-dim-verdict v dim)]
    [(_ _) #:when keepdim? "#:keepdim? needs a tensor and a dim"]
    [((? tensor?) '()) (nonempty-dim-verdict v #f)]
    [((? tensor?) (list (? tensor?))) #t]
    [((? tensor?) _) "a tensor takes one dim or one other tensor"]
    [(_ _) (or (andmap real? rest) "a real comes with reals alone")]))

(define (index-verdict v dim keepdim?)
  (match* (v dim)
    [((? tensor?) (? list?)) "a tensor takes one dim"]
    [((? tensor?) _) (nonempty-dim-verdict v dim)]
    [(_ (? list?)) (or (not keepdim?) "#:keepdim? needs a tensor")]
    [(_ _) "a list argument is required with a procedure"]))

(define (float-verdict t dtype)
  (define d (or dtype (tensor-dtype t)))
  (or (hash-has-key? float-dtype-max d)
      (format "a float dtype is needed, not ~a" d)))

(define (decimals-verdict x decimals)
  (cond
    [(not decimals) #t]
    [(tensor? x) (float-verdict x #f)]
    [else "#:decimals needs a tensor"]))

(define (fits-beside-tensor? x)
  (or (tensor? x) (int64-or-other-real? x)))

(define (remainder-verdict a b)
  (if (or (tensor? a) (tensor? b))
      (or (and (fits-beside-tensor? a) (fits-beside-tensor? b))
          "an exact integer beside a tensor must be an int64")
      (or (and (integer? a) (integer? b))
          "two numbers must be integers")))

(define tolerance/c
  (flat-named-contract 'nonnegative-real
                       (lambda (x) (and (real? x) (>= x 0)))))

(define (same-dtype-verdict a b)
  (define one (tensor-dtype a))
  (define other (tensor-dtype b))
  (or (eq? one other)
      (format "the tensors have different dtypes, ~a and ~a" one other)))

(define (integral-verdict x)
  (define d (and (tensor? x) (tensor-dtype x)))
  (cond
    [(not d) (or (int64-or-other-real? x) "an exact integer beside a tensor must be an int64")]
    [(or (eq? d 'bool) (integer-dtype? d)) #t]
    [else (format "an integer or bool tensor is needed, not ~a" d)]))

(define (xor-verdict vs)
  (match vs
    [(list (? exact-integer?) ...) #t]
    [(list a b)
     (match (integral-verdict a)
       [#t (integral-verdict b)]
       [refusal refusal])]
    [_ "a tensor takes one other operand"]))

(define (number-kind x)
  (cond
    [(exact-integer? x) 1]
    [(real? x) 2]
    [else
     (match (tensor-dtype x)
       ['bool 0]
       [(? integer-dtype?) 1]
       [_ 2])]))

(define (receiver-verdict t other alpha #:bools? [bools? #t])
  (define kind (number-kind t))
  (define other-kind (number-kind other))
  (cond
    [(and (not bools?) (zero? (min kind other-kind))) "a bool tensor cannot be subtracted"]
    [(> other-kind kind)
     (format "a ~a tensor cannot hold the ~a result"
             (tensor-dtype t)
             (if (= 1 other-kind) "integer" "float"))]
    [(and (< kind 2) (not (exact-integer? alpha)))
     (format "a ~a tensor needs an exact integer #:alpha" (tensor-dtype t))]
    [else #t]))

(define fillable/c (or/c real? boolean?))
(define fill-operand/c (or/c tensor? fillable/c))

(define (fill-operand-verdict t value)
  (cond
    [(tensor? value)
     (or (null? (tensor-shape value)) "a tensor to fill with has no dimensions")]
    [else (fill-verdict value (tensor-dtype t))]))

(define (gradient-verdict dtype requires-grad?)
  (or (not requires-grad?)
      (hash-has-key? float-dtype-max dtype)
      (format "a gradient needs a float dtype, not ~a" dtype)))

(define (truncates-to-int64? x)
  (and (rational? x) (int64? (truncate (inexact->exact x)))))

(define (leads-away? start end step)
  (if (positive? step) (< end start) (> end start)))

;; torch.arange's own int64 length. Bounds that lead away yet are one double
;; make it negative, and refused, from a distance of 2|step| - 1.
(define (int64-length start end step)
  (quotient (+ (- end start) step (- (sgn step))) step))

(define (range-verdict dtype requires-grad? start end step)
  (define numbers (list start end step))
  (match-define (list first past stride) (map real->double-flonum numbers))
  (cond
    [(not (and (rational? first) (rational? past))) "the bounds must be finite"]
    [(not (rational? stride)) "the step must be finite"]
    [(zero? stride) "the step must not be 0"]
    [(or (leads-away? first past stride)
         (and (eq? dtype 'int64)
              (andmap exact-integer? numbers)
              (negative? (int64-length start end step))))
     (format "a step of ~a leads away from ~a, starting at ~a" step end start)]
    [(and (integer-dtype? dtype) (not (and (truncates-to-int64? start) (truncates-to-int64? step))))
     (format "the start and the step of an integer range must be ~a" (integer-range-text 'int64))]
    [else (gradient-verdict dtype requires-grad?)]))

(define pool-size/c (or/c index/c (list/c index/c index/c)))

(define pos-size-1d/c (or/c positive-size/c (list/c positive-size/c)))
(define nonneg-size-1d/c (or/c size/c (list/c size/c)))
(define pos-size/c (or/c positive-size/c (list/c positive-size/c positive-size/c)))
(define nonneg-size/c (or/c size/c (list/c size/c size/c)))

(define compare/c (-> tensor? tensor-or-scalar/c tensor?))
(define extremum/c (-> tensor? tensor? tensor?))

(define flatten/c
  (->i ([v any/c])
       ([start (v) (if (tensor? v) index/c none/c)]
        [end (v) (if (tensor? v) index/c none/c)])
       [result any/c]))
