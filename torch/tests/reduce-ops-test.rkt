#lang racket/base

(module+ test
  (require (only-in racket/list combinations range take)
           (only-in racket/match match-define)
           rackunit
           (except-in "../main.rkt" take)
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/race-harness.rkt" seeded-generator)
           (only-in "private/tensor-contents.rkt" check-contents contents first-value integers)
           (only-in "private/within.rkt" bounded-test))

  (define (shuffled-integers . dims)
    (define rng (seeded-generator 67 'shuffled))
    (apply reshape
           (tensor (for/list ([_ (in-range (apply * dims))]) (- (random 19 rng) 9)))
           dims))

  (define ((indices f) t dim #:keepdim? [keepdim? #f])
    (define-values (_best where) (f t dim #:keepdim? keepdim?))
    where)

  (define ((uncorrected f) t [dim #f] #:keepdim? [keepdim? #f])
    (f t dim #:correction 0 #:keepdim? keepdim?))

  (define ((ordered f order) t [dim #f] #:keepdim? [keepdim? #f])
    (f t order dim #:keepdim? keepdim?))

  (define whole-or-many
    `((sum ,sum) (mean ,mean) (std ,(uncorrected std)) (var ,(uncorrected var))
      (amax ,amax) (amin ,amin) (norm ,(ordered norm 'fro))
      (linalg-vector-norm ,(ordered linalg-vector-norm 2))))

  (define predicates `((all ,all) (tensor-any ,tensor-any)))

  (define one-dim
    `((prod ,prod) (argmax ,argmax) (argmin ,argmin)
      (max ,(first-value max)) (min ,(first-value min))
      (max-indices ,(indices max)) (min-indices ,(indices min))))

  (define many-dims
    (append whole-or-many predicates `((logsumexp ,logsumexp))))

  (define ranks (range 5))

  (define (of-rank rank)
    (to (apply integers (take '(2 3 1 2) rank)) 'float32))

  (define (reduced-shape dims axes keepdim?)
    (for/list ([size (in-list dims)] [axis (in-naturals)]
               #:when (or keepdim? (not (memv axis axes))))
      (if (memv axis axes) 1 size)))

  (define (check-shape row t dim axes)
    (match-define (list name f) row)
    (for ([keepdim? (in-list '(#f #t))])
      (check-equal? (shape (f t dim #:keepdim? keepdim?))
                    (reduced-shape (shape t) axes keepdim?)
                    (format "~s" (list name (shape t) dim keepdim?)))))

  (define (axes-of rank)
    (if (zero? rank) '(0) (range rank)))

  (test-case "R1: a list of dimensions goes from the shape, or becomes ones"
    (for* ([rank (in-list ranks)]
           [axes (in-list (combinations (axes-of rank)))]
           #:unless (null? axes)
           [back (in-list (list 0 (max 1 rank)))]
           [row (in-list many-dims)])
      (define dim (map (lambda (axis) (- axis back)) axes))
      (check-shape row (of-rank rank) (reverse dim) axes)))

  (test-case "R1: one dimension goes from the shape, or becomes one"
    (for* ([rank (in-list ranks)]
           [axis (in-list (axes-of rank))]
           [back (in-list (list 0 (max 1 rank)))]
           [row (in-list (append many-dims one-dim))])
      (check-shape row (of-rank rank) (- axis back) (list axis))))

  (test-case "R1: no dimension is every dimension"
    (for* ([rank (in-list ranks)]
           [row (in-list (append whole-or-many predicates `((argmax ,argmax) (argmin ,argmin))))])
      (match-define (list _ f) row)
      (check-shape row (of-rank rank) #f (axes-of rank))
      (check-equal? (contents (f (of-rank rank))) (contents (f (of-rank rank) #f)))))

  (test-case "R1: the empty list is every dimension, but none to all and tensor-any"
    (for* ([rank (in-list ranks)] [row (in-list whole-or-many)])
      (check-shape row (of-rank rank) '() (axes-of rank)))
    (for* ([rank (in-list ranks)] [row (in-list predicates)])
      (match-define (list _ f) row)
      (define t (of-rank rank))
      (check-equal? (contents (f t '())) (contents (ne t 0)))))

  (test-case "R2: squeezing the kept dimension gives the reduction without it"
    (for* ([dim (in-list '(0 1 -1))]
           [row (in-list (append many-dims one-dim))])
      (define t (to (shuffled-integers 2 3 4) 'float64))
      (match-define (list name f) row)
      (check-equal? (contents (squeeze (f t dim #:keepdim? #t) dim))
                    (contents (f t dim))
                    (format "~s" (list name dim)))))

  (test-case "R3: summing twice, over no list and to the last partial sum is the sum"
    (define t (shuffled-integers 3 4 5))
    (check-equal? (contents (sum t '(0 1))) (contents (sum (sum t 1) 0)))
    (check-equal? (contents (sum t '())) (contents (sum t)))
    (for ([dim (in-list '(0 1 2 -1))])
      (check-equal? (contents (select (cumsum t dim) dim -1))
                    (contents (sum t dim)))))

  (test-case "R4: along a dimension, the indices reach the values"
    (for* ([make (in-list (list (lambda () (shuffled-integers 5 6))
                                (lambda () (to (shuffled-integers 5 6) 'float32))))]
           [dim (in-list '(0 1 -1 -2))]
           [row (in-list (list (list max argmax amax) (list min argmin amin)))])
      (match-define (list f arg whole) row)
      (define t (make))
      (define-values (best where) (f t dim #:keepdim? #t))
      (check-equal? (contents (gather t dim where)) (contents best))
      (define-values (flat-best flat-where) (f t dim))
      (check-equal? (contents flat-where) (contents (arg t dim)))
      (check-equal? (contents flat-best) (contents (whole t dim)))
      (check-eq? (dtype where) 'int64)))

  (test-case "R4: against another tensor, the elementwise extremum, broadcast"
    (define a (shuffled-integers 4 3))
    (define b (tensor '(0 -9 9)))
    (check-equal? (contents (max a b)) (contents (maximum a b)))
    (check-equal? (contents (min a b)) (contents (minimum a b))))

  (test-case "PyTorch's sums, means, products and running sums"
    (define m (tensor '((1.0 2.0 4.0) (3.0 -5.0 9.0)) #:dtype 'float64))
    (define i (tensor '((1 2 3) (4 5 6))))
    (check-contents (sum m) '(float64 () (14.0)))
    (check-contents (sum m 0) '(float64 (3) (4.0 -3.0 13.0)))
    (check-contents (sum m 1 #:keepdim? #t) '(float64 (2 1) (7.0 7.0)))
    (check-contents (sum m '(0 1)) '(float64 () (14.0)))
    (check-contents (sum i 1) '(int64 (2) (6 15)))
    (check-contents (sum i #:dtype 'float64) '(float64 () (21.0)))
    (check-contents (mean m) '(float64 () (2.3333333333333335)))
    (check-contents (mean m 0) '(float64 (3) (2.0 -1.5 6.5)))
    (check-contents (mean m -1 #:keepdim? #t)
                    '(float64 (2 1) (2.3333333333333335 2.3333333333333335)))
    (check-contents (mean m '(0 1)) '(float64 () (2.3333333333333335)))
    (check-contents (mean i 1 #:dtype 'float64) '(float64 (2) (2.0 5.0)))
    (check-contents (prod m) '(float64 () (-1080.0)))
    (check-contents (prod m 1) '(float64 (2) (8.0 -135.0)))
    (check-contents (prod m 0 #:keepdim? #t) '(float64 (1 3) (3.0 -10.0 36.0)))
    (check-contents (prod i 0 #:dtype 'float64) '(float64 (3) (4.0 10.0 18.0)))
    (check-contents (cumsum m 1) '(float64 (2 3) (1.0 3.0 7.0 3.0 -2.0 7.0)))
    (check-contents (cumsum i 0) '(int64 (2 3) (1 2 3 5 7 9)))
    (check-contents (cumsum i 0 #:dtype 'float64) '(float64 (2 3) (1.0 2.0 3.0 5.0 7.0 9.0))))

  (test-case "PyTorch's standard deviations, variances and logsumexp"
    (define m (tensor '((1.0 2.0 4.0) (3.0 -5.0 9.0)) #:dtype 'float64))
    (check-contents (std m) '(float64 () (4.546060565661952)))
    (check-contents (std m 1) '(float64 (2) (1.5275252316519465 7.023769168568492)))
    (check-contents (std m #:correction 0) '(float64 () (4.149966532662911)))
    (check-contents (std m 0 #:correction 1/2)
                    '(float64 (3) (1.1547005383792515 4.041451884327381 2.886751345948129)))
    (check-contents (std m '(0 1) #:keepdim? #t) '(float64 (1 1) (4.546060565661952)))
    (check-contents (var m) '(float64 () (20.666666666666668)))
    (check-contents (var m 1) '(float64 (2) (2.333333333333333 49.33333333333333)))
    (check-contents (var m #:correction 0) '(float64 () (17.222222222222225)))
    (check-contents (var m 0 #:correction 1/2)
                    '(float64 (3) (1.3333333333333333 16.333333333333332 8.333333333333334)))
    (check-contents (var m '(0 1) #:keepdim? #t) '(float64 (1 1) (20.666666666666668)))
    (check-contents (logsumexp m 1) '(float64 (2) (4.169846019556286 9.002476514610048)))
    (check-contents (logsumexp m '(0 1) #:keepdim? #t) '(float64 (1 1) (9.010410497532446)))
    (check-contents (logsumexp (tensor '(1000.0 1000.0) #:dtype 'float64) 0)
                    '(float64 () (1000.6931471805599))))

  (test-case "PyTorch's extrema and their indices"
    (define m (tensor '((1.0 2.0 4.0) (3.0 -5.0 9.0)) #:dtype 'float64))
    (define ceiling (tensor 2.5 #:dtype 'float64))
    (check-contents (max m) '(float64 () (9.0)))
    (check-contents ((first-value max) m 1) '(float64 (2) (4.0 9.0)))
    (check-contents ((indices max) m 1) '(int64 (2) (2 2)))
    (check-contents ((first-value max) m 0 #:keepdim? #t) '(float64 (1 3) (3.0 2.0 9.0)))
    (check-contents ((indices max) m 0 #:keepdim? #t) '(int64 (1 3) (1 0 1)))
    (check-contents (max m ceiling) '(float64 (2 3) (2.5 2.5 4.0 3.0 2.5 9.0)))
    (check-contents (min m) '(float64 () (-5.0)))
    (check-contents ((first-value min) m 1) '(float64 (2) (1.0 -5.0)))
    (check-contents ((indices min) m 1) '(int64 (2) (0 1)))
    (check-contents ((first-value min) m 0 #:keepdim? #t) '(float64 (1 3) (1.0 -5.0 4.0)))
    (check-contents ((indices min) m 0 #:keepdim? #t) '(int64 (1 3) (0 1 0)))
    (check-contents (min m ceiling) '(float64 (2 3) (1.0 2.0 2.5 2.5 -5.0 2.5)))
    (check-contents (argmax m) '(int64 () (5)))
    (check-contents (argmax m 0) '(int64 (3) (1 0 1)))
    (check-contents (argmax m 1 #:keepdim? #t) '(int64 (2 1) (2 2)))
    (check-contents (argmin m) '(int64 () (4)))
    (check-contents (argmin m 0) '(int64 (3) (0 1 0)))
    (check-contents (argmin m 1 #:keepdim? #t) '(int64 (2 1) (0 1)))
    (check-contents (amax m) '(float64 () (9.0)))
    (check-contents (amax m 0) '(float64 (3) (3.0 2.0 9.0)))
    (check-contents (amax m '(0 1) #:keepdim? #t) '(float64 (1 1) (9.0)))
    (check-contents (amin m) '(float64 () (-5.0)))
    (check-contents (amin m 0) '(float64 (3) (1.0 -5.0 4.0)))
    (check-contents (amin m '(0 1) #:keepdim? #t) '(float64 (1 1) (-5.0))))

  (test-case "PyTorch's norms"
    (define m (tensor '((1.0 2.0 4.0) (3.0 -5.0 9.0)) #:dtype 'float64))
    (check-contents (norm m) '(float64 () (11.661903789690601)))
    (check-contents (norm m 'fro 1) '(float64 (2) (4.58257569495584 10.723805294763608)))
    (check-contents (norm m 1) '(float64 () (24.0)))
    (check-contents (norm m 3 0)
                    '(float64 (3) (3.0365889718756622 5.104468722001463 9.25602237474319)))
    (check-contents (norm m +inf.0 1) '(float64 (2) (4.0 9.0)))
    (check-contents (norm m -inf.0 1 #:keepdim? #t) '(float64 (2 1) (1.0 3.0)))
    (check-contents (norm (tensor '(3.0 0.0 -4.0)) 0 #:dtype 'float64) '(float64 () (2.0)))
    (check-contents (linalg-vector-norm m 1) '(float64 () (24.0)))
    (check-contents (linalg-vector-norm m 3 0)
                    '(float64 (3) (3.0365889718756622 5.104468722001463 9.25602237474319)))
    (check-contents (linalg-vector-norm m +inf.0 1) '(float64 (2) (4.0 9.0)))
    (check-contents (linalg-vector-norm m -inf.0 1 #:keepdim? #t) '(float64 (2 1) (1.0 3.0)))
    (check-contents (linalg-vector-norm (tensor '(3.0 0.0 -4.0)) 0 #:dtype 'float64)
                    '(float64 () (2.0)))
    (check-contents (linalg-vector-norm m) '(float64 () (11.661903789690601)))
    (check-contents (linalg-vector-norm m 1/2 '(0 1)) '(float64 () (129.5574896676191))))

  (test-case "PyTorch's all and any"
    (define flags (tensor '((1 0) (1 1) (0 0))))
    (check-contents (all flags) '(bool () (0.0)))
    (check-contents (all flags 0) '(bool (2) (0.0 0.0)))
    (check-contents (all flags 1 #:keepdim? #t) '(bool (3 1) (0.0 1.0 0.0)))
    (check-contents (all flags '(0 1)) '(bool () (0.0)))
    (check-contents (tensor-any flags) '(bool () (1.0)))
    (check-contents (tensor-any flags 0) '(bool (2) (1.0 1.0)))
    (check-contents (tensor-any flags 1 #:keepdim? #t) '(bool (3 1) (1.0 1.0 0.0)))
    (check-contents (tensor-any flags '(0 1)) '(bool () (1.0))))

  (test-case "plain values keep racket's max, min, argmax and argmin"
    (check-equal? (max 1 3 2) 3)
    (check-equal? (min 1 3 2) 1)
    (check-equal? (argmax car '((1 a) (3 b))) '(3 b))
    (check-equal? (argmin car '((3 b) (1 a))) '(1 a)))

  (define t (tensor '((1.0 2.0) (3.0 4.0))))
  (define i (tensor '((1 2) (3 4))))
  (define empty-rows (zeros 0 3))

  (define refusals
    `((sum ,(lambda () (sum t 2)) ,(lambda () (sum t -3)) ,(lambda () (sum t '(0 -2)))
           ,(lambda () (sum t '(0 2))) ,(lambda () (sum (tensor 1.0) 1)))
      (mean ,(lambda () (mean i)) ,(lambda () (mean i 0)) ,(lambda () (mean t #:dtype 'int64))
            ,(lambda () (mean t '(1 1))))
      (std ,(lambda () (std i)) ,(lambda () (std t 2)))
      (var ,(lambda () (var i 0)) ,(lambda () (var t '(0 0))))
      (norm ,(lambda () (norm i)) ,(lambda () (norm t 'nuc)) ,(lambda () (norm t 2 2))
            ,(lambda () (norm t #:dtype 'int64)))
      (linalg-vector-norm ,(lambda () (linalg-vector-norm i))
                          ,(lambda () (linalg-vector-norm t 'fro))
                          ,(lambda () (linalg-vector-norm t 2 '(0 0))))
      (prod ,(lambda () (prod t '(0 1))) ,(lambda () (prod t #:keepdim? #t))
            ,(lambda () (prod t 2)))
      (max ,(lambda () (max t 2.0)) ,(lambda () (max 2.0 t)) ,(lambda () (max t #:keepdim? #t))
           ,(lambda () (max t t #:keepdim? #t)) ,(lambda () (max t 0 1)) ,(lambda () (max t 2))
           ,(lambda () (max empty-rows)) ,(lambda () (max empty-rows 0)))
      (min ,(lambda () (min t 2.0)) ,(lambda () (min 2.0 t)) ,(lambda () (min t #:keepdim? #t))
           ,(lambda () (min empty-rows)) ,(lambda () (min empty-rows -2)))
      (argmax ,(lambda () (argmax empty-rows)) ,(lambda () (argmax empty-rows 0))
              ,(lambda () (argmax t 2)) ,(lambda () (argmax t '(0)))
              ,(lambda () (argmax car)) ,(lambda () (argmax car '((1)) #:keepdim? #t)))
      (argmin ,(lambda () (argmin empty-rows)) ,(lambda () (argmin empty-rows 0))
              ,(lambda () (argmin t -3)))
      (amax ,(lambda () (amax empty-rows)) ,(lambda () (amax empty-rows 0))
            ,(lambda () (amax empty-rows '(1 0))) ,(lambda () (amax t 2)))
      (amin ,(lambda () (amin empty-rows '())) ,(lambda () (amin empty-rows 0))
            ,(lambda () (amin t '(0 0))))
      (all ,(lambda () (all t 2)))
      (tensor-any ,(lambda () (tensor-any t '(0 0))))
      (logsumexp ,(lambda () (logsumexp t '())) ,(lambda () (logsumexp t 2)))
      (cumsum ,(lambda () (cumsum t 2)) ,(lambda () (cumsum t '(0))))))

  (test-case "R13: what a reduction cannot take is refused, blaming the caller"
    (check-refusals "reduce-ops-test" refusals)
    (check-exn exn:fail:contract?
               (lambda () (keyword-apply argmax '(#:keepdim) '(#t) (list t 1)))
               "the keyword is #:keepdim?"))

  (test-case "R13: a dimension of size 0 beside the reduced one is no refusal"
    (for ([f (in-list (list amax amin argmax argmin (first-value max) (first-value min)))])
      (check-equal? (shape (f empty-rows 1)) '(0))))

  (test-case "R14: gradients agree with finite differences"
    (define x (tensor '((0.3 -1.2 2.5) (1.7 0.9 -0.6)) #:dtype 'float64))
    (for ([(f position)
           (in-indexed
            (list sum
                  (lambda (x) (sum x '(0 1)))
                  (lambda (x) (sum x 1 #:keepdim? #t))
                  mean
                  (lambda (x) (mean x 0))
                  prod
                  (lambda (x) (prod x 1))
                  std
                  (lambda (x) (std x 1 #:correction 0))
                  var
                  (lambda (x) (var x 0 #:correction 1/2))
                  amax
                  (lambda (x) (amax x 1))
                  (lambda (x) (amin x '(0 1)))
                  (lambda (x) (logsumexp x 1))
                  (lambda (x) (logsumexp x '(0 1)))
                  (lambda (x) (cumsum x 1))
                  norm
                  (lambda (x) (norm x 3 0))
                  (lambda (x) (norm x 1))
                  linalg-vector-norm
                  (lambda (x) (linalg-vector-norm x 5/2 1 #:keepdim? #t))
                  (lambda (x) ((first-value max) x 1))
                  (lambda (x) ((first-value min) x 0))))])
      (check-true (gradcheck f (list x)) (format "case ~a" position))))

  (define along-one-dim
    (append whole-or-many predicates one-dim
            `((cumsum ,cumsum) (logsumexp ,logsumexp) (max ,max) (min ,min))))

  (for ([row (in-list along-one-dim)])
    (match-define (list name f) row)
    (bounded-test (format "R16: a thousand calls of ~a leave nothing" name)
      (define x (ones 4 4))
      (check-nothing-stays 1000 65536 (lambda () (f x 1)))
      (check-equal? (shape x) '(4 4)))))
