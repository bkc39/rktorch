#lang racket/base

(require (only-in racket/dict in-dict)
         (only-in racket/math pi)
         torch)

(define quarter-turns (list 0 (/ pi 4) (/ pi 2) (* 3 (/ pi 4))))

(define (creating-tensors)
  (define x (empty-tensor 3 4))
  (values (shape x) (zeros 2 3) (ones 2 3)))

(define (random-tensors-and-seeding)
  (manual-seed! 1729)
  (define random₁ (rand 2 3))
  (define random₂ (rand 2 3))
  (manual-seed! 1729)
  (define random₃ (rand 2 3))
  (define random₄ (rand 2 3))
  (values random₁ random₂ random₃ random₄))

(define (tensor-shapes)
  (define x (empty-tensor 2 2 3))
  (values (shape (empty-like x)) (zeros-like x) (ones-like x) (rand-like x)))

(define (tensors-from-data)
  (values (tensor '((3.1415926 2.71828) (1.61803 0.0072897)))
          (tensor '(2 3 5 7 11 13 17 19))
          (tensor '#(#(2 4 6) #(3 6 9)))))

(define (data-types)
  (define a (ones 2 3 #:dtype 'int16))
  (define b (* (rand 2 3 #:dtype 'float64) 20.0))
  (define c (to b 'int32))
  (values a b c))

(define (arithmetic)
  (define units (+ (zeros 2 2) 1))
  (define twos (* (ones 2 2) 2))
  (define threes (~> (ones 2 2) (* 7) (- 1) (/ 2)))
  (define fours (pow twos 2))
  (define sqrt2s (pow twos 0.5))
  (define powers2 (pow twos (tensor '((1 2) (3 4)))))
  (define fives (+ units fours))
  (define dozens (* threes fours))
  (values threes fours sqrt2s powers2 fives dozens))

(define (broadcasting)
  (define r (rand 2 4))
  (define doubled (~> (ones 1 4) (* 2) (* r)))
  (define a (ones 4 3 2))
  (values r
          doubled
          (* a (rand 3 2))
          (* a (rand 3 1))
          (* a (rand 1 2))))

(define (common-functions)
  (define a (~> (rand 2 4) (* 2) (- 1)))
  (values a (abs a) (ceil a) (floor a) (clamp a #:min -0.5 #:max 0.5)))

(define (trigonometry)
  (define angles (tensor quarter-turns))
  (define sines (sin angles))
  (values angles sines (asin sines)))

(define (logic-and-reductions)
  (define d (tensor '((1.0 2.0) (3.0 4.0))))
  (values (bitwise-xor (tensor '(1 5 11)) (tensor '(2 7 10)))
          (eq d (ones 1 2))
          (max d)
          (item (max d))
          (mean d)
          (std d)
          (prod d)
          (unique (tensor '(1 2 1 2 1 2)))))

(define (vectors-and-matrices)
  (define v1 (tensor '(1.0 0.0 0.0)))
  (define v2 (tensor '(0.0 1.0 0.0)))
  (define m1 (rand 2 2))
  (define m2 (tensor '((3.0 0.0) (0.0 3.0))))
  (define m3 (@ m1 m2))
  (define-values (u s vh) (linalg-svd m3))
  (values (linalg-cross v2 v1) m1 m3 s (@ (* u s) vh)))

(define (altering-in-place)
  (define angles (tensor quarter-turns))
  (sin! angles)
  (define a (ones 2 2))
  (define b (rand 2 2))
  (add! a b)
  (mul! b b)
  (values angles a b))

(define (writing-into-a-tensor)
  (define a (rand 2 2))
  (define b (rand 2 2))
  (define c (zeros 2 2))
  (copy! c (@ a b))
  (define product (clone c))
  (uniform! c)
  (values (@ a b) product c))

(define (copying)
  (define a (ones 2 2))
  (define alias a)
  (define b (clone a))
  (ref! a 0 1 561)
  (values alias b))

(define (cloning-with-autograd)
  (define a (rand 2 2 #:requires-grad? #t))
  (define b (clone a))
  (define c (~> a detach clone))
  (values a (requires-grad? b) (requires-grad? c)))

(define (moving-to-an-accelerator)
  (define my-device (accelerator-if-available))
  (define x (rand 2 2 #:device my-device))
  (define y (to (rand 2 2) my-device))
  (~> (+ x y) device device-type))

(define (changing-the-number-of-dimensions)
  (define a (rand 3 226 226))
  (define b (unsqueeze a 0))
  (define c (rand 1 20))
  (define d (rand 2 2))
  (define e (~> (rand 3) (unsqueeze 1) (* (ones 4 3 2))))
  (define batch-me (rand 3 226 226))
  (unsqueeze! batch-me 0)
  (values (shape b) (shape (squeeze c 0)) (shape (squeeze d 0)) e (shape batch-me)))

(define (reshaping)
  (define output3d (rand 6 20 20))
  (define input1d (reshape output3d (* 6 20 20)))
  (values (shape output3d) (shape input1d)))

(define (racket-data)
  (define data (vector 1.0 1.0 1.0))
  (define t (tensor data))
  (vector-set! data 1 23.0)
  (values t (tensor->list t)))

(define tour
  (list creating-tensors
        random-tensors-and-seeding
        tensor-shapes
        tensors-from-data
        data-types
        arithmetic
        broadcasting
        common-functions
        trigonometry
        logic-and-reductions
        vectors-and-matrices
        altering-in-place
        writing-into-a-tensor
        copying
        cloning-with-autograd
        moving-to-an-accelerator
        changing-the-number-of-dimensions
        reshaping
        racket-data))

(define (section-results)
  (for/list ([section (in-list tour)])
    (cons (object-name section) (call-with-values section list))))

(module+ main
  (for ([(section values) (in-dict (section-results))])
    (displayln section)
    (for-each println values)))

(module+ test
  (require (only-in racket/list flatten)
           (only-in racket/match match-define)
           rackunit
           (only-in "private/twin.rkt" check-twin))

  (define results (make-immutable-hasheq (section-results)))

  (define (plain v)
    (cond
      [(tensor? v) (~> v detach (to 'float64) tensor->list)]
      [(symbol? v) (symbol->string v)]
      [else v]))

  (define (check-values section actual expected)
    (define given (flatten (map plain actual)))
    (define wanted (flatten expected))
    (check-equal? (length given) (length wanted) (symbol->string section))
    (for ([a (in-list given)] [e (in-list wanted)])
      (check-within a e 1e-4 (symbol->string section))))

  (define (check-section section expected)
    (test-case (symbol->string section)
      (check-values section (hash-ref results section) expected)))

  (check-section 'creating-tensors '((3 4) (0 0 0 0 0 0) (1 1 1 1 1 1)))
  (check-section 'random-tensors-and-seeding
                 (let ([draws '((0.3126 0.3791 0.3087 0.0736 0.4216 0.0691)
                                (0.2332 0.4047 0.2162 0.9927 0.4128 0.5938))])
                   (append draws draws)))
  (check-section 'tensors-from-data
                 '((3.1416 2.7183 1.6180 0.0073) (2 3 5 7 11 13 17 19) (2 4 6 3 6 9)))
  (check-section 'arithmetic
                 '((3 3 3 3) (4 4 4 4) (1.4142 1.4142 1.4142 1.4142)
                   (2 4 8 16) (5 5 5 5) (12 12 12 12)))
  (check-section 'trigonometry
                 '((0 0.7854 1.5708 2.3562) (0 0.7071 1 0.7071) (0 0.7854 1.5708 0.7854)))
  (check-section 'logic-and-reductions
                 '((3 2 1) (1 0 0 0) (4) 4 (2.5) (1.2910) (24) (1 2)))
  (check-section 'copying '((1 561 1 1) (1 1 1 1)))
  (check-section 'reshaping '((6 20 20) (2400)))
  (check-section 'racket-data '((1 1 1) (1 1 1)))

  (test-case "shapes like another tensor's"
    (match-define (list like zeros-like-x ones-like-x rand-like-x)
      (hash-ref results 'tensor-shapes))
    (check-equal? like '(2 2 3))
    (check-true (equal zeros-like-x (zeros 2 2 3)))
    (check-true (equal ones-like-x (ones 2 2 3)))
    (check-equal? (shape rand-like-x) '(2 2 3))
    (check-equal? (numel (unique rand-like-x)) 12))

  (test-case "data types"
    (match-define (list a b c) (hash-ref results 'data-types))
    (check-equal? (map dtype (list a b c)) '(int16 float64 int32))
    (check-equal? (tensor->list c)
                  (for/list ([x (in-list (tensor->list b))]) (inexact->exact (truncate x))))
    (check > (item (max b)) 10.0))

  (test-case "broadcasting repeats the shorter factor"
    (match-define (list r doubled by-both by-rows by-columns) (hash-ref results 'broadcasting))
    (check-true (allclose doubled (* r 2)))
    (for ([product (in-list (list by-both by-rows by-columns))] [drawn (in-list '(6 3 2))])
      (check-equal? (shape product) '(4 3 2))
      (check-equal? (numel (unique product)) drawn)))

  (test-case "common functions agree with Racket's"
    (match-define (list a magnitude up down clamped) (hash-ref results 'common-functions))
    (define draws (tensor->list a))
    (check-equal? (tensor->list magnitude) (map abs draws))
    (check-equal? (tensor->list up) (map ceiling draws))
    (check-equal? (tensor->list down) (map floor draws))
    (check-equal? (tensor->list clamped)
                  (for/list ([x (in-list draws)]) (max -0.5 (min 0.5 x)))))

  (test-case "vectors and matrices"
    (match-define (list cross m1 m3 _ rebuilt) (hash-ref results 'vectors-and-matrices))
    (check-equal? (tensor->list cross) '(0.0 0.0 -1.0))
    (check-true (allclose m3 (* m1 3)))
    (check-true (allclose rebuilt m3 #:atol 1e-5)))

  (test-case "altering tensors in place"
    (match-define (list sines total square) (hash-ref results 'altering-in-place))
    (check-true (allclose sines (tensor (map sin quarter-turns)) #:atol 1e-6))
    (check-true (allclose square (pow (- total 1) 2) #:atol 1e-6))
    (match-define (list expected product redrawn) (hash-ref results 'writing-into-a-tensor))
    (check-true (equal expected product))
    (check-false (equal redrawn product)))

  (test-case "clones and autograd"
    (match-define (list _ b-tracked? c-tracked?) (hash-ref results 'cloning-with-autograd))
    (check-equal? (list b-tracked? c-tracked?) '(#t #f)))

  (test-case "moving to an accelerator"
    (check-equal? (hash-ref results 'moving-to-an-accelerator)
                  (list (device-type (accelerator-if-available)))))

  (test-case "changing the number of dimensions"
    (match-define (list b-shape c-shape d-shape e batched)
      (hash-ref results 'changing-the-number-of-dimensions))
    (check-equal? (list b-shape c-shape d-shape (shape e) batched)
                  '((1 3 226 226) (20) (2 2) (4 3 2) (1 3 226 226)))
    (check-equal? (numel (unique e)) 3))

  (check-twin "tensors" (hash-remove results 'racket-data) check-values))
