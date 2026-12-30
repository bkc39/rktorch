#lang racket/base

(require (only-in racket/contract/base flat-named-contract list/c listof or/c)
         (only-in racket/list append* argmax drop-right last take take-right)
         (only-in racket/match match match* match-define)
         (only-in racket/math exact-floor)
         (only-in "autocast.rkt" autocast-enabled?)
         (only-in "contracts.rkt" dim-verdict float-verdict same-dtype-verdict)
         (only-in "creation-ops.rkt" size/c)
         (only-in "fill-rule.rkt" fill-verdict)
         (only-in "ops.rkt" tensor-device tensor-dtype tensor-shape)
         (only-in "structs.rkt" tensor?))

(provide adaptive-size/c
         matrix-batch/c
         operands-rest/c
         real-matrix/c
         square/c
         vector/c
         bmm-verdict
         cosine-verdict
         cross-verdict
         einsum-verdict
         interpolate-verdict
         new-dim-verdict
         one-dtype-verdict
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

(define (float32-or-float64? t)
  (and (memq (tensor-dtype t) '(float32 float64)) #t))

(define matrix-batch/c
  (tensor-contract 'matrix-batch (lambda (t) (= 3 (rank t)))))

(define vector/c
  (tensor-contract 'vector (lambda (t) (= 1 (rank t)))))

(define real-matrix/c
  (tensor-contract 'float32-or-float64-matrix
                   (lambda (t) (and (float32-or-float64? t) (<= 2 (rank t))))))

(define square/c
  (tensor-contract 'square-float32-or-float64-matrix
                   (lambda (t)
                     (match (reverse (tensor-shape t))
                       [(list* n n _) (float32-or-float64? t)]
                       [_ #f]))))

(define operands-rest/c
  (or/c (listof tensor?) (list/c (listof tensor?))))

(define adaptive-size/c
  (or/c size/c (list/c (or/c #f size/c) (or/c #f size/c))))

(define (float-tensor? t)
  (eq? #t (float-verdict t #f)))

(define (one-dtype-verdict ts)
  (match ts
    ['() #t]
    [(cons t others)
     (define (same? other) (eq? (tensor-dtype t) (tensor-dtype other)))
     (define mixed (findf (lambda (other) (not (same? other))) others))
     (cond
       [(not mixed) #t]
       [(and (andmap float-tensor? ts) (autocast-enabled? (tensor-device t))) #t]
       [else (same-dtype-verdict t mixed)])]))

(define (bmm-verdict a b)
  (match* ((tensor-shape a) (tensor-shape b))
    [((list n _ k) (list n k _)) (one-dtype-verdict (list a b))]
    [(s u) (format "the shapes ~s and ~s are not (B n k) and (B k m)" s u)]))

(define (length-along shape dim)
  (match shape
    ['() 1]
    [_ (list-ref shape (if (negative? dim) (+ dim (length shape)) dim))]))

(define (cross-verdict a b dim)
  (define s (tensor-shape a))
  (define u (tensor-shape b))
  (define in-range (dim-verdict a dim))
  (cond
    [(not (= (length s) (length u))) (format "the shapes ~s and ~s differ in rank" s u)]
    [(string? in-range) in-range]
    [(= 3 (length-along s dim) (length-along u dim)) (one-dtype-verdict (list a b))]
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
  (define one-dtype (one-dtype-verdict (list a b)))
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

;; each letter of a term with the length it names; a term of any other text
;; names none, since libtorch refuses it
(define (named-lengths term shape)
  (match (regexp-match #px"^([a-zA-Z ]*)([.]{3})?([a-zA-Z ]*)$" term)
    [(list _ before dots after)
     (define leading (letters before))
     (define trailing (letters after))
     (define named (+ (length leading) (length trailing)))
     (if ((if dots <= =) named (length shape))
         (append (map cons leading (take shape (length leading)))
                 (map cons trailing (take-right shape (length trailing))))
         (format "~s names ~a dimensions of the shape ~s" term named shape))]
    [_ '()]))

(define (clash named agree?)
  (let loop ([named named] [seen (hasheqv)])
    (match named
      ['() #f]
      [(cons (cons letter n) more)
       (define before (hash-ref seen letter n))
       (if (agree? before n)
           (loop more (hash-set seen letter (if (= before 1) n before)))
           (format "~a names the lengths ~a and ~a" letter before n))])))

(define (broadcast? m n)
  (or (= m n) (= m 1) (= n 1)))

(define (einsum-verdict equation operands)
  (define ts (operand-list operands))
  (match-define (cons inputs _) (regexp-split #rx"->" equation))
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
         (one-dtype-verdict ts))]))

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
    [else (fill-verdict (real->double-flonum (or value 0)) (tensor-dtype t))]))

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
  (cond
    [(and value (not (zero? value))) (format "#:mode '~a takes no #:value" mode)]
    [(not (and (<= 1 dims 3) (memv (- (rank t) dims) '(1 2))))
     (format "#:mode '~a pads the last one to three dims of a tensor of one or two more" mode)]
    [(ormap beyond? pairs lengths)
     (format "#:mode '~a has too few elements in the shape ~s" mode (tensor-shape t))]
    [else #t]))

(define (scaled-length n scale)
  (exact-floor (* n (exact->inexact scale))))

(define (resized-lengths t size scale)
  (define lengths (spatial-lengths t))
  (define (per-dim v)
    (if (list? v) v (map (lambda (_) v) lengths)))
  (if size
      (per-dim size)
      (map scaled-length lengths (per-dim scale))))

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
    [else
     (define resized (resized-lengths t size scale))
     (or (not (memv 0 (append lengths resized)))
         (format "lengths ~s cannot become ~s: none may be 0" lengths resized))]))
