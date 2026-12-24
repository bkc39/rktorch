#lang racket/base

(require (only-in racket/list
                  drop-right first last list-set range remove-duplicates rest)
         (only-in racket/match match* match-define)
         (only-in racket/string string-contains? string-prefix?)
         (only-in "parity-manifest.rkt"
                  argument-default argument-kind argument-length argument-name entry-arguments
                  entry-aten required?)
         (only-in "parity-values.rkt" spec-shape))

(provide alternates
         candidates
         variant-ladder)

;; One rung of the ladder: the first tensor's shape and values, and the
;; companion that says how the other tensors follow from it.
(struct rung (shape values companion index-shape) #:transparent)

(define all-values '(normal uniform stepped int64 bool float64))
(define spatial '((4 4 5) (4 4 5 6) (4 4 4 5 6)))
(define square '((3 3) (2 3 3)))

(define (rungs shapes values companions #:index [index-shapes '(leading)])
  (for*/list ([companion (in-list companions)]
              [value (in-list values)]
              [shape (in-list shapes)]
              [index-shape (in-list index-shapes)])
    (rung shape value companion index-shape)))

(define ladder
  (append (rungs '((3 4)) all-values '(same) #:index '(leading same))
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
          (rungs '(()) all-values '(same))))

(define variant-ladder
  (append (rungs '((3 4)) '(normal stepped) '(same filled labels))
          (rungs spatial '(normal) '(kernel filled))
          (rungs square '(normal) '(same leading))
          (rungs '((3 4)) '(nonfinite) '(same))
          (rungs '((3 1)) '(normal) '(same))))

(define (companion-shape shape companion)
  (match* (companion shape)
    [('scalar _) '()]
    [('reversed _) (reverse shape)]
    [('batched _) (cons 2 shape)]
    [('kernel (list* batch channels spatial)) (list* batch channels (map (lambda (_) 2) spatial))]
    [('trailing (cons _ _)) (list (last shape))]
    [((or 'leading 'labels) (cons n _)) (list n)]
    [(_ _) shape]))

(define (nested shape element)
  (define strides
    (for/list ([i (in-range (length shape))])
      (apply * (list-tail shape (add1 i)))))
  (let build ([shape shape] [strides strides] [offset 0])
    (if (null? shape)
        (element offset)
        (for/list ([i (in-range (first shape))])
          (build (rest shape) (rest strides) (+ offset (* i (first strides))))))))

(define ((scattered position) i)
  (modulo (+ position (* i (+ 2 (modulo position 4)))) 7))

(define (halved n)
  (exact->inexact (/ n 2)))

(define (definite position shape)
  (nested shape
          (lambda (i)
            (define n (last shape))
            (define-values (row column) (quotient/remainder (modulo i (* n n)) n))
            (cond
              [(= row column) (+ 3.0 position row)]
              [else (halved (/ 1 (+ row column)))]))))

(define (tensor-of values shape [position 0])
  (define (data element) (nested shape element))
  (case values
    [(normal) `(randn ,@shape)]
    [(uniform) `(rand ,@shape)]
    [(nonfinite) `(nonfinite ,@shape)]
    [(stepped) `(float32 ,(data (compose1 halved (scattered position))))]
    [(float64) `(float64 ,(data (compose1 halved (scattered position))))]
    [(int64) `(int64 ,(data (compose1 add1 (scattered position))))]
    [(index) `(int64 ,(data (lambda (i) (modulo i 2))))]
    [(bool) `(bool ,(data (compose1 (lambda (n) (if (< n 3) 1 0)) (scattered position))))]
    [(definite) `(float32 ,(definite position shape))]))

(define (named? arg . fragments)
  (define name (symbol->string (argument-name arg)))
  (for/or ([fragment (in-list fragments)])
    (string-contains? name fragment)))

(define (tensor-spec arg position r)
  (match-define (rung shape values companion index-shape) r)
  (define own-shape (if (zero? position) shape (companion-shape shape companion)))
  (cond
    [(named? arg "index" "indices")
     (tensor-of 'index (companion-shape shape index-shape))]
    [(named? arg "mask" "condition") (tensor-of 'bool shape 1)]
    [(and (positive? position) (memq companion '(labels indexed))) (tensor-of 'index own-shape)]
    [else (tensor-of values own-shape position)]))

(define (list-spec op arg position r)
  (match-define (rung shape values _ index-shape) r)
  (cond
    [(named? arg "indices") (list (tensor-of 'index (companion-shape shape index-shape)))]
    [(string-prefix? op "_f") (list (tensor-of values shape position)
                                    (tensor-of values (append shape '(2)) position))]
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

(define (required-spec arg position r)
  (case (argument-kind arg)
    [(int-array) (int-array-spec arg (rung-shape r))]
    [(int64) (int64-spec arg)]
    [(bool) (named? arg "train")]
    [(scalar double) (list-ref '(0.125 0.5 0.25 0.75) (modulo position 4))]
    [(scalar-list) '(0.5 2.0)]
    [else #f]))

(define (filled-spec arg position r)
  (case (argument-kind arg)
    [(optional-tensor) (tensor-spec arg position r)]
    [(optional-scalar optional-double) (+ -0.5 (halved position))]
    [(optional-int64) 1]
    [else #f]))

(define (derived-spec op arg position r)
  (case (argument-kind arg)
    [(tensor mutable-tensor) (tensor-spec arg position r)]
    [(tensor-list mutable-tensor-list optional-tensor-list) (list-spec op arg position r)]
    [else
     (or (and (eq? (rung-companion r) 'filled) (filled-spec arg position r))
         (if (or (required? arg) (null? (argument-default arg)))
             (required-spec arg position r)
             (argument-default arg)))]))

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
   '((0) (1) (2) (0 1) (1 1) (2 2))))

(define (tensor-alternates shape)
  (define shapes
    (remove-duplicates
     (append (list shape)
             (if (null? shape) '() (list (rest shape)))
             (for/list ([companion (in-list '(trailing leading scalar))])
               (companion-shape shape companion)))))
  (for*/list ([values (in-list '(normal uniform bool index))]
              [other (in-list shapes)])
    (tensor-of values other 1)))

(define (kind-alternates kind v shape)
  (case kind
    [(bool) (list (not v))]
    [(int64) (list (add1 v) (sub1 v) (+ v 2) 0 1 2 3 -1)]
    [(scalar double) (list (+ v 1.0) (* v 2.0) 0.5 2.0 1.0 -0.5 0.25 3.0 0.0)]
    [(int-array) (int-array-alternates v)]
    [(scalar-list) (list (cons (+ 1.0 (first v)) (rest v)) (map add1 v))]
    [(optional-int64) (if v '(#f) '(1 0 2 3 6))]
    [(optional-scalar optional-double) (if v '(#f) '(0.5 -0.5 2.0 1.0))]
    [(optional-int-array) (if v '(#f) '((0) (1) (0 1) (2 2) (4 4) (1 1 1)))]
    [(optional-dtype) (if v '(#f) '(float64 int64))]
    [(optional-tensor)
     (if v (list #f (tensor-of 'uniform (spec-shape v) 1)) (tensor-alternates shape))]
    [(optional-tensor-list) (list (cons #f v) (append v v))]
    [(optional-generator) '((generator 7))]
    [else '()]))

;; the argument lists that differ from base in the argument at position alone
(define (alternates e base position)
  (define v (list-ref base position))
  (define kind (argument-kind (list-ref (entry-arguments e) position)))
  (define shape (or (ormap spec-shape base) '()))
  (for/list ([other (in-list (remove* (list v) (kind-alternates kind v shape)))])
    (list-set base position other)))
