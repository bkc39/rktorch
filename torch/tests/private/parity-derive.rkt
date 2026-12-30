#lang racket/base

(require (only-in racket/list
                  drop-right first last list-set make-list range remove-duplicates rest)
         (only-in racket/match match match* match-define)
         (only-in racket/string string-contains? string-prefix?)
         (only-in "parity-manifest.rkt"
                  argument-default argument-kind argument-length argument-name entry-arguments
                  entry-aten required?)
         (only-in "parity-values.rkt" spec-dtype spec-shape))

(provide alternates
         candidates
         exact-scalars-ladder
         inexact-scalars-ladder
         infinity-ladder
         large-scalars-ladder
         nan-ladder
         one-element-ladder
         scalar-kind?
         variant-ladder)

(struct rung (first-shape values companion index-shape scalars) #:transparent)

(define all-values '(normal uniform stepped int64 bool float64))
(define spatial '((4 4 5) (4 4 5 6) (4 4 4 5 6)))
(define square '((3 3) (2 3 3)))

(define (rungs shapes values companions
               #:index [index-shapes '(leading)]
               #:scalars [scalars 'derived])
  (for*/list ([companion (in-list companions)]
              [value (in-list values)]
              [shape (in-list shapes)]
              [index-shape (in-list index-shapes)])
    (rung shape value companion index-shape scalars)))

(define ladder
  (append (rungs '((3 4)) all-values '(same) #:index '(leading same))
          (rungs '((3 4)) '(int64) '(same) #:scalars 'exact)
          (rungs spatial '(normal) '(kernel same))
          (rungs '((3 4)) '(normal stepped) '(filled scalar labels))
          (rungs '((3 4)) '(normal uniform) '(reversed trailing leading))
          (rungs '((4)) all-values '(same filled))
          (rungs spatial '(uniform int64) '(kernel same))
          (rungs spatial '(normal) '(filled labels))
          (rungs square '(definite normal) '(same leading))
          (rungs '((3 4) (4 4 5 6) (4 4 4 5 6)) '(normal) '(indexed) #:index '(same))
          (rungs square '(normal) '(batched))
          (rungs '((3 2)) '(normal) '(same))
          (rungs '((3 4)) '(infinite nan) '(same))
          (rungs '(()) all-values '(same))))

(define variant-ladder
  (append (rungs '((3 4)) '(normal stepped) '(same filled labels))
          (rungs spatial '(normal) '(kernel filled))
          (rungs square '(normal) '(same leading))
          (rungs '((3 4)) '(nan) '(same))
          (rungs '((3 1)) '(normal) '(same))))

(define one-element-ladder (rungs '(() (1)) '(normal) '(same)))

(define (ladder-of #:scalars [scalars 'derived] . all-values)
  (remove-duplicates
   (for*/list ([values (in-list all-values)]
               [r (in-list (append (rungs '((2 1 3 3) (2 3 3)) '(normal) '(same)) ladder))])
     (struct-copy rung r [values values] [scalars scalars]))))

(define nan-ladder (ladder-of 'nan 'tied 'tied-int64))
(define infinity-ladder (ladder-of 'infinite))
(define exact-scalars-ladder (ladder-of 'int64 #:scalars 'exact))
(define large-scalars-ladder (ladder-of 'large-int64 #:scalars 'large))
(define inexact-scalars-ladder (ladder-of 'int64 #:scalars 'inexact))

(define (companion-shape shape companion)
  (match* (companion shape)
    [('scalar _) '()]
    [('reversed _) (reverse shape)]
    [('batched _) (cons 2 shape)]
    [('kernel (list* batch channels spatial)) (list* batch channels (map (lambda (_) 2) spatial))]
    [('trailing (cons _ _)) (list (last shape))]
    [((or 'leading 'labels) (cons n _)) (list n)]
    [(_ _) shape]))

(define tied '(0.0 8.0 0.5 1.0 8.0 -1.0 8.0 12.0 -12.0 0.25 1.0 -8.0))
(define tied-with-nan '(0.0 +nan.0 0.5 1.0 +nan.0 -1.0 8.0 +inf.0 -12.0 0.25 1.0 -8.0))
(define tied-with-infinities '(0.0 -inf.0 0.5 1.0 +inf.0 -1.0 8.0 +inf.0 -inf.0 0.25 1.0 -8.0))

(define no-double-holds (add1 (expt 2 53)))

(define (tied-in-part period position)
  (define n (length period))
  (for/list ([v (in-list period)] [i (in-naturals)])
    (if (odd? i)
        (list-ref period (modulo (+ i (* 2 position)) n))
        v)))

(define (scattered position)
  (for/list ([i (in-range 7)])
    (modulo (+ position (* i (+ 2 (modulo position 4)))) 7)))

(define (halved n)
  (exact->inexact (/ n 2)))

(define (diagonally-dominant position n)
  (for*/list ([row (in-range n)] [column (in-range n)])
    (if (= row column)
        (+ 3.0 position row)
        (/ (list-ref (scattered position) (modulo (+ column (* n row)) 7)) 8.0))))

(define (tensor-of values shape [position 0])
  (define (cycle dtype period) `(cycle ,dtype ,period ,@shape))
  (case values
    [(normal) `(randn ,@shape)]
    [(uniform) `(rand ,@shape)]
    [(tied) (cycle 'float32 (tied-in-part tied position))]
    [(nan) (cycle 'float32 (tied-in-part tied-with-nan position))]
    [(infinite) (cycle 'float32 (tied-in-part tied-with-infinities position))]
    [(tied-int64) (cycle 'int64 (map (lambda (v) (inexact->exact (ceiling v)))
                                     (tied-in-part tied position)))]
    [(zero) (cycle 'float32 '(0.0))]
    [(fractional) (cycle 'float32 '(0.25 0.75 0.5))]
    [(stepped) (cycle 'float32 (map halved (scattered position)))]
    [(float64) (cycle 'float64 (map halved (scattered position)))]
    [(int64) (cycle 'int64 (map add1 (scattered position)))]
    [(large-int64) (cycle 'int64 (map (lambda (n) (+ no-double-holds n)) (scattered position)))]
    [(index) (cycle 'int64 '(0 1))]
    [(bool) (cycle 'bool (map (lambda (n) (if (< n 3) 1 0)) (scattered position)))]
    [(definite) (cycle 'float32 (diagonally-dominant position (last shape)))]))

(define (named? arg . fragments)
  (define name (symbol->string (argument-name arg)))
  (for/or ([fragment (in-list fragments)])
    (string-contains? name fragment)))

(define (tensor-spec arg position r)
  (match-define (rung shape values companion index-shape _) r)
  (define own-shape (if (zero? position) shape (companion-shape shape companion)))
  (cond
    [(named? arg "index" "indices")
     (tensor-of 'index (companion-shape shape index-shape))]
    [(named? arg "mask" "condition") (tensor-of 'bool shape 1)]
    [(and (positive? position) (memq companion '(labels indexed))) (tensor-of 'index own-shape)]
    [else (tensor-of values own-shape position)]))

(define (foreach-or-fused? op)
  (or (string-prefix? op "_foreach_") (string-prefix? op "_fused_")))

(define (list-spec op arg position r)
  (match-define (rung shape values _ index-shape _) r)
  (cond
    [(named? arg "indices") (list (tensor-of 'index (companion-shape shape index-shape)))]
    [(foreach-or-fused? op)
     (list (tensor-of values shape position) (tensor-of values (append shape '(2)) position))]
    [else (list (tensor-of values shape position) (tensor-of values shape (add1 position)))]))

(define (cycled n . items)
  (for/list ([_ (in-range n)] [item (in-cycle (in-list items))])
    item))

(define (int-array-spec arg shape)
  (define n (argument-length arg))
  (define rank (length shape))
  (define spatial-rank (if (> rank 2) (- rank 2) (max 1 rank)))
  (cond
    [(named? arg "dim" "axis" "axes" "source" "destination") (range (or n 1))]
    [(and (not n) (named? arg "size" "shape")) shape]
    [(named? arg "pad") (cycled (or n spatial-rank) 1 0)]
    [(named? arg "dilation") (cycled (or n spatial-rank) 1)]
    [(named? arg "kernel") (cycled (or n spatial-rank) 2)]
    [(named? arg "stride") (cycled (or n spatial-rank) 2 1)]
    [else (cycled (or n (max 1 rank)) 2 1)]))

(define (int64-spec arg)
  (cond
    [(memq (argument-name arg) '(dim1 axis1)) 1]
    [(named? arg "dim" "axis" "index" "start" "mode") 0]
    [(named? arg "groups" "reduction") 1]
    [else 2]))

(define (words arg)
  (case (argument-name arg)
    [(UPLO) '("L" "U")]
    [(approximate) '("none" "tanh")]
    [(driver) '("gelsd" "gelss" "gels" "gelsy")]
    [(equation) '("ij,jk->ik" "ij,jk->ki" "ij,jk->i")]
    [(indexing) '("ij" "xy")]
    [(interpolation) '("linear" "lower" "higher" "midpoint" "nearest")]
    [(mode) '("reflect" "replicate" "circular" "complete" "r")]
    [(norm) '("forward" "ortho" "backward")]
    [(ord p) '("fro" "nuc")]
    [(padding) '("valid" "same")]
    [(padding_side) '("right" "left")]
    [(reduce) '("sum" "prod" "mean" "amax" "amin" "add" "multiply")]
    [(rounding_mode) '("trunc" "floor")]
    [(side) '("left" "right")]
    [else (error 'parity-derive "no words for a string named ~a" (argument-name arg))]))

(define (required-spec arg position r)
  (case (argument-kind arg)
    [(int-array) (int-array-spec arg (rung-first-shape r))]
    [(int64) (int64-spec arg)]
    [(bool) (switches-training-on? arg)]
    [(scalar double)
     (if (eq? 'n (argument-name arg))
         2.0
         (list-ref '(0.125 0.5 0.25 0.75) (modulo position 4)))]
    [(scalar-list) '(0.5 2.0)]
    [(string) (first (words arg))]
    [else #f]))

(define (filled-spec arg position r)
  (case (argument-kind arg)
    [(optional-tensor) (tensor-spec arg position r)]
    [(optional-scalar optional-double) (+ -0.5 (halved position))]
    [(optional-int64) 1]
    [else #f]))

(define (scalar-spec position scalars)
  (list-ref (case scalars
              [(exact) '(3 2 5 3)]
              [(large) (map (lambda (n) (+ no-double-holds n)) '(4 2 4 2))]
              [(inexact) '(0.75 1.5 2.5 0.75)])
            (modulo position 4)))

(define (scalar-kind? arg)
  (memq (argument-kind arg) '(scalar optional-scalar scalar-list)))

(define (chosen-scalars arg position r)
  (define scalars (rung-scalars r))
  (cond
    [(or (eq? 'derived scalars) (not (scalar-kind? arg))) #f]
    [(eq? 'scalar-list (argument-kind arg))
     (list (scalar-spec position scalars) (scalar-spec (add1 position) scalars))]
    [else (scalar-spec position scalars)]))

(define (switches-training-on? arg)
  (and (eq? 'bool (argument-kind arg)) (named? arg "train")))

(define (derived-spec op arg position r)
  (define chosen (chosen-scalars arg position r))
  (define filled
    (and (eq? 'filled (rung-companion r)) (filled-spec arg position r)))
  (cond
    [(memq (argument-kind arg) '(tensor mutable-tensor)) (tensor-spec arg position r)]
    [(memq (argument-kind arg) '(tensor-list mutable-tensor-list optional-tensor-list))
     (list-spec op arg position r)]
    [chosen chosen]
    [filled filled]
    [(or (required? arg) (switches-training-on? arg)) (required-spec arg position r)]
    [else (argument-default arg)]))

(define (candidates e #:ladder [steps ladder])
  (remove-duplicates
   (for/list ([r (in-list steps)])
     (for/list ([arg (in-list (entry-arguments e))] [position (in-naturals)])
       (derived-spec (entry-aten e) arg position r)))))

(define (int-array-alternates v)
  (append
   (for*/list ([step (in-list '(1 -1))] [i (in-range (length v))])
     (list-set v i (+ step (list-ref v i))))
   (list (map add1 v) (cons 2 v) (append v '(0)) (append v '(1)))
   (if (> (length v) 1) (list (drop-right v 1) (rest v)) '())
   '((0) (1) (2) (0 1) (1 1) (2 2) ())))

(define (tensors-in-place-of-none shape)
  (define shapes
    (remove-duplicates
     (append (list shape)
             (if (null? shape) '() (list (rest shape)))
             (for/list ([companion (in-list '(trailing leading scalar))])
               (companion-shape shape companion)))))
  (for*/list ([values (in-list '(normal uniform bool index))]
              [other (in-list shapes)])
    (tensor-of values other 1)))

(define other-integers '((1 0) (0) (2 1) (1 2 3 4 5 6 7) (2 0 1)))
(define other-booleans '((1 0) (0 1) (0) (1)))
(define other-reals '(uniform normal fractional stepped zero tied nan float64))

(define (square? shape)
  (match shape
    [(list _ ... n n) #t]
    [_ #f]))

(define (int32-in-place-of shape)
  (match shape
    ['() '((int32 1) (int32 0))]
    [(list n) (list `(int32 ,(range 1 (add1 n))) `(int32 ,(make-list n 1)))]))

(define (tensors-in-place-of spec)
  (define shape (spec-shape spec))
  (define dtype (spec-dtype spec))
  (define (cycles periods)
    (for/list ([period (in-list periods)]) `(cycle ,dtype ,period ,@shape)))
  (case dtype
    [(int64 int16 int8 uint8) (cycles other-integers)]
    [(int32) (int32-in-place-of shape)]
    [(bool) (cycles other-booleans)]
    [(complex64) (list `(complex (rand ,@shape) (randn ,@shape)))]
    [else
     (for/list ([values (in-list (if (square? shape) (cons 'definite other-reals) other-reals))])
       (tensor-of values shape 3))]))

(define (lists-in-place-of specs)
  (define replaced
    (for/list ([spec (in-list specs)] #:when spec) (tensors-in-place-of spec)))
  (if (null? replaced)
      '()
      (for/list ([i (in-range (apply min (map length replaced)))])
        (for/list ([others (in-list replaced)]) (list-ref others i)))))

(define exact-alternates (list 2 0 -1 no-double-holds))

(define (float-alternates v)
  (list (+ v 1.0) (* v 2.0) 0.5 2.0 1.0 -0.5 0.25 3.0 0.0))

(define (optional-float-alternates v)
  (if v '(#f) '(0.5 -0.5 2.0 1.0)))

(define (kind-alternates arg v shape)
  (case (argument-kind arg)
    [(bool) (list (not v))]
    [(int64) (list (add1 v) (sub1 v) (+ v 2) 0 1 2 3 -1)]
    [(double) (float-alternates v)]
    [(scalar) (append (float-alternates v) exact-alternates)]
    [(int-array) (int-array-alternates v)]
    [(scalar-list) (list (cons (+ 1.0 (first v)) (rest v)) (map add1 v))]
    [(optional-int64) (if v '(#f) '(1 0 2 3 6))]
    [(optional-double) (optional-float-alternates v)]
    [(optional-scalar) (append (optional-float-alternates v) exact-alternates)]
    [(optional-int-array) (if v '(#f ()) '((0) (1) (0 1) (2 2) (4 4) (1 1 1) ()))]
    [(optional-dtype) (if v '(#f) '(float64 int64))]
    [(tensor mutable-tensor) (tensors-in-place-of v)]
    [(optional-tensor) (if v (cons #f (tensors-in-place-of v)) (tensors-in-place-of-none shape))]
    [(tensor-list mutable-tensor-list) (lists-in-place-of v)]
    [(optional-tensor-list) (append (list (cons #f v) (append v v)) (lists-in-place-of v))]
    [(optional-generator) '((generator 7))]
    [(string) (words arg)]
    [(optional-string) (cons #f (words arg))]
    [(optional-memory-format) '(#f contiguous-format preserve-format channels-last)]
    [else '()]))

(define (alternates e base position)
  (define v (list-ref base position))
  (define arg (list-ref (entry-arguments e) position))
  (define shape (or (ormap spec-shape base) '()))
  (for/list ([other (in-list (remove* (list v) (kind-alternates arg v shape)))])
    (list-set base position other)))
