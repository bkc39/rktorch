#lang racket/base

(require (only-in racket/contract/base flat-named-contract list/c listof or/c)
         (only-in racket/dict in-dict)
         (only-in racket/list append* argmax drop-right last range take)
         (only-in racket/match match match* match-define)
         (only-in racket/math exact-floor)
         (only-in racket/string string-contains?)
         (only-in "autocast.rkt" autocast-enabled?)
         (only-in "contracts.rkt"
                  dim-verdict float-verdict lengths-along same-dtype-verdict)
         (only-in "creation-ops.rkt" size/c)
         (only-in "device-type.rkt" device-type)
         (only-in "fill-rule.rkt" fill-verdict)
         (only-in "ops.rkt" tensor-device tensor-dtype tensor-shape)
         (only-in "structs.rkt" tensor?))

(provide adaptive-size/c
         castable-matrix/c
         castable-square/c
         matrix-batch/c
         operands-rest/c
         square/c
         vector/c
         bmm-verdict
         cosine-verdict
         cross-verdict
         einsum-verdict
         interpolate-verdict
         new-dim-verdict
         pad-verdict
         pool-verdict
         shuffle-verdict
         solve-verdict
         operand-list
         resized-lengths)

(define (rank t)
  (length (tensor-shape t)))

(define (tensor-contract name good?)
  (flat-named-contract name (lambda (x) (and (tensor? x) (good? x)))))

(define (on-cpu? t)
  (eq? 'cpu (device-type (tensor-device t))))

(define (autocast-on? t)
  (autocast-enabled? (tensor-device t)))

(define (float32-or-float64? t)
  (and (memq (tensor-dtype t) '(float32 float64)) #t))

;; only the CPU's autocast casts linear algebra, and it leaves the determinant out
(define (castable? t)
  (or (float32-or-float64? t) (and (float-tensor? t) (on-cpu? t) (autocast-on? t))))

(define matrix-batch/c
  (tensor-contract 'matrix-batch (lambda (t) (= 3 (rank t)))))

(define vector/c
  (tensor-contract 'vector (lambda (t) (= 1 (rank t)))))

(define castable-matrix/c
  (tensor-contract 'float32-or-float64-matrix
                   (lambda (t) (and (castable? t) (<= 2 (rank t))))))

(define (square-of/c good-dtype?)
  (tensor-contract 'square-float32-or-float64-matrix
                   (lambda (t)
                     (match (reverse (tensor-shape t))
                       [(list* n n _) (good-dtype? t)]
                       [_ #f]))))

(define square/c (square-of/c float32-or-float64?))
(define castable-square/c (square-of/c castable?))

(define operands-rest/c
  (or/c (listof tensor?) (list/c (listof tensor?))))

(define adaptive-size/c
  (or/c size/c (list/c (or/c #f size/c) (or/c #f size/c))))

(define (float-tensor? t)
  (eq? #t (float-verdict t #f)))

(define (autocast-joins? t dtypes)
  (and (andmap (lambda (dtype) (memq dtype '(float16 bfloat16 float32))) dtypes)
       (autocast-on? t)))

(define (cast-dtype-verdict a b)
  (or (autocast-joins? a (list (tensor-dtype a) (tensor-dtype b)))
      (same-dtype-verdict a b)))

(define (bmm-verdict a b)
  (match* ((tensor-shape a) (tensor-shape b))
    [((list n _ k) (list n k _)) (cast-dtype-verdict a b)]
    [(s u) (format "the shapes ~s and ~s are not (B n k) and (B k m)" s u)]))

(define (cross-verdict a b dim)
  (define s (tensor-shape a))
  (define u (tensor-shape b))
  (define in-range (dim-verdict a dim))
  (define (three-along? shape)
    (equal? '(3) (lengths-along shape dim)))
  (cond
    [(not (= (length s) (length u))) (format "the shapes ~s and ~s differ in rank" s u)]
    [(string? in-range) in-range]
    [(andmap three-along? (list s u)) (same-dtype-verdict a b)]
    [else (format "the shapes ~s and ~s are not both of length 3 along dim ~a" s u dim)]))

(define (solve-verdict a b left?)
  (define s (tensor-shape a))
  (define u (tensor-shape b))
  (define unknowns (last s))
  (define vectors? (or (= 1 (length u)) (equal? u (drop-right s 1))))
  (define equations
    (match (reverse u)
      ['() #f]
      [(cons n _) #:when (or vectors? (not left?)) n]
      [(list* _ n _) n]))
  (define one-dtype
    (if (on-cpu? a) (cast-dtype-verdict a b) (same-dtype-verdict a b)))
  (cond
    [(string? one-dtype) one-dtype]
    [(not equations) "the right-hand side has no dimensions"]
    [(and vectors? (not left?)) "#:left? #f needs a matrix on the right-hand side"]
    [(= unknowns equations) #t]
    [else (format "the shapes ~s and ~s are not those of a system of equations" s u)]))

(define (operand-list operands)
  (match operands
    [(list (? list? ts)) ts]
    [_ operands]))

(define (letters text)
  (filter char-alphabetic? (string->list text)))

;; a dimension under `...` is named by its place from the right; a term of any
;; other text names none, since libtorch refuses it
(define (named-lengths term shape)
  (match (regexp-match #px"^([a-zA-Z ]*)(?:([.]{3})([a-zA-Z ]*))?$" term)
    [(list _ before dots after)
     (define leading (letters before))
     (define trailing (letters (or after "")))
     (define others (- (length shape) (length leading) (length trailing)))
     (if ((if dots >= =) others 0)
         (map cons (append leading (range (sub1 others) -1 -1) trailing) shape)
         (format "~s names ~a dimensions of the shape ~s"
                 term (- (length shape) others) shape))]
    [_ '()]))

(define (clash named agree?)
  (let loop ([named named] [seen (hasheqv)])
    (match named
      ['() #f]
      [(cons (cons name n) more)
       (define before (hash-ref seen name n))
       (if (agree? before n)
           (loop more (hash-set seen name (if (= before 1) n before)))
           (format "~a names the lengths ~a and ~a" (if (char? name) name "...") before n))])))

(define (broadcast? m n)
  (or (= m n) (= m 1) (= n 1)))

(define (output-name? outputs named)
  (match outputs
    ['()
     (define used (map car (append* named)))
     (lambda (name) (or (not (char? name)) (not (memv name (cdr (memv name used))))))]
    [(cons output _)
     (define kept (letters output))
     (define dots? (string-contains? output "..."))
     (lambda (name) (if (char? name) (memv name kept) dots?))]))

;; libtorch first sums what one operand alone has, integers into int64; it
;; needs one dtype only for a product that sums as well, and has elements
(define (summed-product-verdict a b named-a named-b output?)
  (define (summed named)
    (for/list ([(name n) (in-dict named)] #:unless (or (= n 1) (output? name)))
      name))
  (define in-a (summed named-a))
  (define in-b (summed named-b))
  (define alone-a (remv* in-b in-a))
  (define alone-b (remv* in-a in-b))
  (define (factor-dtype t alone)
    (if (or (null? alone) (float-tensor? t)) (tensor-dtype t) 'int64))
  (define dtypes (list (factor-dtype a alone-a) (factor-dtype b alone-b)))
  (define (empty-factor? named alone)
    (for/or ([(name n) (in-dict named)])
      (and (zero? n) (not (memv name alone)))))
  (cond
    [(equal? alone-a in-a) #t]
    [(or (empty-factor? named-a alone-a) (empty-factor? named-b alone-b)) #t]
    [(or (apply eq? dtypes) (autocast-joins? a dtypes)) #t]
    [else (apply format "a summed product needs one dtype, not ~a and ~a" dtypes)]))

(define (einsum-verdict equation operands)
  (define ts (operand-list operands))
  (match-define (cons inputs outputs) (regexp-split #rx"->" equation))
  (define terms (regexp-split #rx"," inputs))
  (cond
    [(null? ts) "at least one operand is needed"]
    [(not (= (length terms) (length ts)))
     (format "~s is for ~a operands, not ~a" equation (length terms) (length ts))]
    [else
     (define named (map named-lengths terms (map tensor-shape ts)))
     (or (findf string? named)
         (ormap (lambda (term) (clash term =)) named)
         (clash (append* named) broadcast?)
         (match* (ts named)
           [((list a b) (list named-a named-b))
            (summed-product-verdict a b named-a named-b (output-name? outputs named))]
           [(_ _) #t]))]))

(define (cosine-verdict a b dim)
  (if (or (float-tensor? a) (float-tensor? b))
      (dim-verdict (argmax rank (list a b)) dim)
      "one of the tensors needs a float dtype"))

(define (new-dim-verdict t dim)
  (define r (rank t))
  (or (<= (- (add1 r)) dim r)
      (format "a new dim must be from ~a to ~a for the shape ~s"
              (- (add1 r)) r (tensor-shape t))))

(define (shuffle-verdict t factor)
  (define shape (tensor-shape t))
  (match (reverse shape)
    [(list* _ _ channels _)
     (or (zero? (remainder channels (* factor factor)))
         (format "~a channels do not divide by the square of ~a" channels factor))]
    [_ (format "the shape ~s is not (... C H W)" shape)]))

(define (pool-verdict kernel padding)
  (or (andmap (lambda (k p) (<= p (quotient k 2))) kernel padding)
      (format "the padding ~s is above half the kernel ~s" padding kernel)))

(define (count-pairs counts)
  (match counts
    ['() '()]
    [(list* before after more) (cons (list before after) (count-pairs more))]))

(define (pad-verdict t padding mode value)
  (define shape (tensor-shape t))
  (cond
    [(odd? (length padding)) "the padding is a count before and a count after for each dim"]
    [else
     (define pairs (count-pairs padding))
     (define padded (min (length pairs) (length shape)))
     (define lengths (take (reverse shape) padded))
     (if (eq? mode 'constant)
         (constant-pad-verdict t pairs lengths value)
         (edge-pad-verdict t pairs lengths mode value))]))

(define (length-cropped pair n)
  (match-define (list before after) pair)
  (+ n (min before 0) (min after 0)))

(define (constant-pad-verdict t pairs lengths value)
  (define (cropped-away? pair n)
    (negative? (length-cropped pair n)))
  (cond
    [(< (length lengths) (length pairs))
     (format "~a pairs of counts are too many for the shape ~s"
             (length pairs) (tensor-shape t))]
    [(ormap cropped-away? pairs lengths)
     (format "the shape ~s is too small for the crop" (tensor-shape t))]
    [(ormap positive? (append* pairs))
     (fill-verdict (real->double-flonum (or value 0)) (tensor-dtype t) #:wraps? #f)]
    [else #t]))

(define (edge-pad-verdict t pairs lengths mode value)
  (define dims (length pairs))
  ;; libtorch wraps what a crop leaves, and past that it reads memory it never set
  (define (most pair n)
    (match mode
      ['reflect (sub1 n)]
      ['circular (length-cropped pair n)]
      ['replicate +inf.0]))
  (define (beyond? pair n)
    (> (apply max pair) (most pair n)))
  (define (emptied? pair n)
    (<= (apply + n pair) 0))
  (cond
    [(and value (not (zero? value))) (format "#:mode '~a takes no #:value" mode)]
    [(not (and (<= 1 dims 3) (memv (- (rank t) dims) '(1 2))))
     (format "#:mode '~a pads the last one to three dims of a tensor of one or two more" mode)]
    [(ormap beyond? pairs lengths)
     (format "#:mode '~a has too few elements in the shape ~s" mode (tensor-shape t))]
    ;; libtorch's gradient would be memory it never set
    [(and (eq? mode 'reflect) (= dims 3) (ormap emptied? pairs lengths))
     (format "#:mode 'reflect leaves no elements of the shape ~s" (tensor-shape t))]
    [else #t]))

(define (scaled n scale)
  (* n (real->double-flonum scale)))

(define (per-dim v lengths)
  (if (list? v) v (map (lambda (_) v) lengths)))

(define (resized-lengths t size scale)
  (define lengths (spatial-lengths t))
  (if size
      (per-dim size lengths)
      (map (lambda (n scale) (exact-floor (scaled n scale))) lengths (per-dim scale lengths))))

(define (spatial-lengths t)
  (match (tensor-shape t)
    [(list* _ _ lengths) lengths]
    [_ '()]))

(define spatial-dims
  (hasheq 'nearest '(1 2 3)
          'nearest-exact '(1 2 3)
          'area '(1 2 3)
          'linear '(1)
          'bilinear '(2)
          'bicubic '(2)
          'trilinear '(3)))

(define (interpolate-verdict t size scale mode corners-given? antialias?)
  (define lengths (spatial-lengths t))
  (define dims (length lengths))
  (define target (or size scale))
  (cond
    [(not (memv dims (hash-ref spatial-dims mode)))
     (format "#:mode '~a does not resize the shape ~s" mode (tensor-shape t))]
    [(eq? (not size) (not scale)) "one of #:size and #:scale-factor is needed"]
    [(and (list? target) (not (= dims (length target))))
     (format "~s has not one entry for each of the ~a dims resized" target dims)]
    [(and corners-given? (memq mode '(nearest nearest-exact area)))
     (format "#:mode '~a takes no #:align-corners?" mode)]
    [(and antialias? (not (memq mode '(bilinear bicubic))))
     (format "#:mode '~a takes no #:antialias?" mode)]
    [(and (memv 0 lengths) (not (and size (eq? mode 'area) (all-ones? (per-dim size lengths)))))
     (format "the shape ~s has no elements to resize" (tensor-shape t))]
    [(and scale (ormap past-int64? lengths (per-dim scale lengths)))
     (format "the scale is too large for the lengths ~s" lengths)]
    [else
     (define resized (resized-lengths t size scale))
     (cond
       [(eq? mode 'area) (area-verdict t resized)]
       [(memv 0 resized) (format "lengths ~s cannot become ~s: none may be 0" lengths resized)]
       [else #t])]))

(define (past-int64? n scale)
  (>= (scaled n scale) (expt 2.0 63)))

(define (all-ones? lengths)
  (andmap (lambda (n) (= n 1)) lengths))

;; libtorch takes the mean, of any shape and of floats only, when every length becomes 1
(define (area-verdict t resized)
  (match-define (list* batch channels lengths) (tensor-shape t))
  (define volume? (= 3 (length lengths)))
  (cond
    [(all-ones? resized) (float-verdict t #f)]
    [(and volume? (zero? channels))
     (format "#:mode 'area needs a channel in the shape ~s" (tensor-shape t))]
    [(and (not volume?) (memv 0 (list* batch channels resized))) #t]
    [else (float-verdict t #f)]))
