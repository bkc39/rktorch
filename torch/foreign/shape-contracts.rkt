#lang racket/base

(require (only-in racket/contract/base
                  flat-named-contract list/c listof non-empty-listof or/c)
         (only-in racket/list count drop first remove-duplicates split-at take)
         (only-in racket/match == match)
         (only-in "contracts.rkt"
                  bool-tensor/c dim-verdict from-the-front lengths-along lengths-of
                  same-dtype-verdict)
         (only-in "device-type.rkt" device-type)
         (only-in "fill-rule.rkt" assignment-verdict fill-verdict integer-bounds)
         (only-in "ops.rkt"
                  float-dtype-max item size/c tensor-device tensor-dtype tensor-shape)
         (only-in "raw/tensor.rkt" integer-dtype?)
         (only-in "structs.rkt" tensor?))

(provide divide-verdict
         expand-verdict
         extents-rest/c
         grid-verdict
         index-vector?
         index-write-verdict
         indexing-verdict
         listed
         mask?
         one-hot-verdict
         position?
         randint-verdict
         repeat-verdict
         repeats-verdict
         repeats/c
         scatter-verdict
         shape-rest/c
         sizes/c
         spec-dims
         split-size/c
         split-verdict
         tensors-rest/c
         vector-or-matrix/c)

(define (rest-or-list/c items/c)
  (or/c (list/c items/c) items/c))

(define sizes/c (listof size/c))
(define split-size/c (or/c size/c sizes/c))
(define shape-rest/c (rest-or-list/c sizes/c))
(define extents-rest/c (rest-or-list/c (listof (or/c -1 size/c))))
(define tensors-rest/c (rest-or-list/c (non-empty-listof tensor?)))

(define (listed arguments)
  (match arguments
    [(list (? list? items)) items]
    [_ arguments]))

(define (rank-of t)
  (length (tensor-shape t)))

(define vector-or-matrix/c
  (flat-named-contract 'vector-or-matrix
                       (lambda (x) (and (tensor? x) (<= 1 (rank-of x) 2)))))

(define repeats/c
  (or/c size/c
        (flat-named-contract
         'integer-tensor-of-rank-0-or-1
         (lambda (x)
           (and (tensor? x) (integer-dtype? (tensor-dtype x)) (< (rank-of x) 2))))))

(define (refusal verdict)
  (and (string? verdict) verdict))

(define (length-along t dim)
  (first (lengths-along (tensor-shape t) dim)))

(define (divide-verdict t dim)
  (if (null? (tensor-shape t))
      "a tensor without dimensions has no pieces"
      (dim-verdict t dim)))

(define (split-verdict t sizes dim)
  (cond
    [(refusal (divide-verdict t dim))]
    [else
     (define n (length-along t dim))
     (match sizes
       [(? list?)
        (or (= n (apply + sizes))
            (format "the sizes must add up to ~a, the length of dim ~a" n dim))]
       [0 (or (zero? n) (format "pieces of size 0 do not make up a length of ~a" n))]
       [_ #t])]))

(define (repeats-verdict t repeats dim)
  (define shape (tensor-shape t))
  (cond
    [(and dim (null? shape)) "a tensor without dimensions takes no dim"]
    [(refusal (dim-verdict t dim))]
    [(not (tensor? repeats)) #t]
    [else
     (define n (if dim (length-along t dim) (apply * shape)))
     (match (tensor-shape repeats)
       [(or '() '(1) (list (== n))) #t]
       [(list given) (format "one count or ~a of them are needed, not ~a" n given)])]))

(define (repeat-verdict t counts)
  (define rank (rank-of t))
  (or (<= rank (length counts))
      (format "~a counts are needed, one for each dim" rank)))

(define (expand-verdict t sizes)
  (define shape (tensor-shape t))
  (define added (- (length sizes) (length shape)))
  (cond
    [(negative? added) (format "a size is needed for each dim of the shape ~s" shape)]
    [else
     (define-values (leading own) (split-at sizes added))
     (define kept (map (lambda (size n) (if (= size -1) n size)) own shape))
     (cond
       [(memv -1 leading) "-1 keeps a dim, and a new leading dim has no length to keep"]
       [(not (andmap (lambda (size n) (or (= n 1) (= size n))) kept shape))
        (format "the shape ~s does not stretch to ~s" shape sizes)]
       [(<= (expt 2 63) (apply * (append leading kept))) "the result has 2^63 elements or more"]
       [else #t])]))

(define (grid-verdict ts)
  (match (remove-duplicates (map tensor-dtype ts))
    [_ #:when (ormap (lambda (t) (< 1 (rank-of t))) ts)
       "each tensor must be a vector, or have no dimensions"]
    [(list _) #t]
    [dtypes (format "the tensors have different dtypes: ~a" dtypes)]))

(define (one-hot-verdict t num-classes)
  (or (positive? num-classes)
      (not (memv 0 (tensor-shape t)))
      "an empty tensor needs num-classes"))

(define (longer? lengths bounds [exempt #f])
  (for/or ([n (in-list lengths)] [bound (in-list bounds)] [axis (in-naturals)])
    (and (> n bound) (not (eqv? axis exempt)))))

(define (scatter-verdict t dim index v)
  (define shape (lengths-of t))
  (define lengths (lengths-of index))
  (define source (if (tensor? v) (lengths-of v) lengths))
  (cond
    [(refusal (dim-verdict t dim))]
    [(refusal (if (tensor? v) (same-dtype-verdict t v) (fill-verdict v (tensor-dtype t))))]
    [(memv 0 lengths) #t]
    [(not (= (length shape) (length lengths) (length source)))
     (format "an index of shape ~s does not have the ranks of the target and the source" lengths)]
    [(longer? lengths shape (from-the-front dim (length shape)))
     (format "an index of shape ~s is too long for a target of shape ~s" lengths shape)]
    [(longer? lengths source)
     (format "an index of shape ~s is too long for a source of shape ~s" lengths source)]
    [else #t]))

(define (dtype-bounds dtype)
  (match dtype
    ['bool (values 0 1)]
    [(? integer-dtype?)
     (define-values (lowest past) (integer-bounds dtype))
     (values lowest (sub1 past))]
    [_
     (define greatest (hash-ref float-dtype-max dtype))
     (values (- greatest) greatest)]))

(define significand-bits
  (hasheq 'float16 11 'bfloat16 8 'float32 24 'float64 53))

(define (spacing n bits)
  (expt 2 (max 0 (- (integer-length (abs n)) bits))))

(define (to-nearest n bits)
  (define step (spacing n bits))
  (* step (round (/ n step))))

;; ATen reaches the half dtypes by way of float32, which rounds twice.
(define (cast n bits)
  (to-nearest (if (< bits 24) (to-nearest n 24) n) bits))

;; Where ATen's random_ moves the ends of a range for a float dtype.
(define (drawn-ends low high bits)
  (define below (cast (add1 low) bits))
  (define above (cast (sub1 high) bits))
  (values (if (< below low) (+ below (spacing (add1 low) bits)) low)
          (if (>= above high) (- above (spacing (sub1 high) bits)) high)))

(define (rounded-away? low high dtype)
  (define bits (hash-ref significand-bits dtype #f))
  (define-values (first past) (if bits (drawn-ends low high bits) (values low high)))
  (>= first past))

(define (randint-verdict low high dtype)
  (define-values (least greatest) (dtype-bounds dtype))
  (cond
    [(>= low high) (format "low must be less than high, and ~a is not less than ~a" low high)]
    [(not (<= least low (sub1 high) greatest))
     (format "a ~a tensor does not hold every integer from ~a up to ~a"
             dtype low (sub1 high))]
    [(rounded-away? low high dtype)
     (format "rounded to ~a, nothing is left of the range from ~a up to ~a" dtype low (sub1 high))]
    [else #t]))

(define mask? bool-tensor/c)

(define (index-vector? spec)
  (or (list? spec) (vector? spec) (and (tensor? spec) (pair? (tensor-shape spec)))))

(define (position? spec)
  (or (exact-integer? spec) (and (tensor? spec) (null? (tensor-shape spec)))))

(define (ellipsis? spec)
  (eq? spec '...))

(define (spec-dims spec)
  (cond
    [(or (not spec) (ellipsis? spec)) 0]
    [(mask? spec) (rank-of spec)]
    [else 1]))

(define (positions-verdict positions n)
  (match (findf (lambda (i) (not (< (- -1 n) i n))) positions)
    [#f #t]
    [outside (format "index ~a is out of range for a dim of length ~a" outside n)]))

(define (mask-verdict mask lengths)
  (define covered (take lengths (rank-of mask)))
  (or (equal? (tensor-shape mask) covered)
      (format "the mask shape ~s is not that of the dims it covers, ~s"
              (tensor-shape mask) covered)))

(define (named-positions spec)
  (match spec
    [(? exact-integer?) (list spec)]
    [(? vector?) (vector->list spec)]
    [_ (and (list? spec) spec)]))

(define (spec-verdict spec lengths)
  (cond
    [(mask? spec) (mask-verdict spec lengths)]
    [(named-positions spec)
     => (lambda (positions) (positions-verdict positions (first lengths)))]
    [else #t]))

(define (indexing-verdict t specs)
  (define shape (tensor-shape t))
  (define spare (- (length shape) (apply + (map spec-dims specs))))
  (cond
    [(negative? spare) (format "too many indices for a ~a-d tensor" (length shape))]
    [(< 1 (count ellipsis? specs)) "at most one '... is allowed"]
    [else
     (for/fold ([verdict #t] [lengths shape] #:result verdict)
               ([spec (in-list specs)] #:break (string? verdict))
       (if (ellipsis? spec)
           (values #t (drop lengths spare))
           (values (spec-verdict spec lengths) (drop lengths (spec-dims spec)))))]))

(define (single-on-cpu? v)
  (and (= 1 (apply * (tensor-shape v))) (eq? 'cpu (device-type (tensor-device v)))))

(define (index-write-verdict t v specs)
  (define dtype (tensor-dtype t))
  (cond
    [(refusal (indexing-verdict t specs))]
    [(not (tensor? v)) (assignment-verdict v dtype)]
    [(eq? (tensor-dtype v) dtype) #t]
    [else
     (match (filter index-vector? specs)
       ['() #t]
       [(list (? mask?)) #:when (single-on-cpu? v) (fill-verdict (item v) dtype)]
       [_ (same-dtype-verdict t v)])]))
