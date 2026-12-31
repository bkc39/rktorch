#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/list make-list)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" contract-violation? blamed refused-by?)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/race-harness.rkt" seeded-generator))

  (test-case "grad of sum(x*x) is 2x"
    (define x (requires-grad! (tensor '(1.0 2.0 3.0))))
    (check-true (requires-grad? x))
    (backward! (sum (mul x x)))
    (check-equal? (tensor->list (grad x)) '(2.0 4.0 6.0)))

  (test-case "grad before backward errors"
    (define x (requires-grad! (tensor '(1.0 2.0))))
    (check-exn exn:fail? (lambda () (grad x))))

  (test-case "with-no-grad suspends recording and restores the mode"
    (check-true (grad-enabled?))
    (define x (requires-grad! (tensor '(1.0 2.0))))
    (define y (with-no-grad (mul x x)))
    (check-true (grad-enabled?))
    (check-exn exn:fail? (lambda () (backward! (sum y)))))

  (test-case "with-no-grad restores the mode on escape"
    (check-exn exn:fail?
               (lambda () (with-no-grad (error 'boom "escape"))))
    (check-true (grad-enabled?)))

  (test-case "detach leaves the graph"
    (define x (requires-grad! (tensor '(1.0 2.0))))
    (define d (detach (mul x x)))
    (check-false (requires-grad? d))
    (check-equal? (tensor->list d) '(1.0 4.0)))

  (test-case "grad shares storage: zero-grad! resets accumulation"
    (define x (requires-grad! (tensor '(1.0 2.0))))
    (backward! (sum (mul x x)))
    (check-equal? (tensor->list (grad x)) '(2.0 4.0))
    (zero-grad! x)
    (check-equal? (tensor->list (grad x)) '(0.0 0.0))
    (backward! (sum (mul x x)))
    (check-equal? (tensor->list (grad x)) '(2.0 4.0)))

  (test-case "zero-grad! before any backward is a no-op"
    (define x (requires-grad! (tensor '(1.0 2.0))))
    (zero-grad! x))

  (test-case "has-grad? and maybe-grad track gradient accumulation"
    (define x (requires-grad! (tensor '(1.0 2.0))))
    (check-false (has-grad? x))
    (check-false (maybe-grad x))
    (backward! (sum (mul x x)))
    (check-true (has-grad? x))
    (check-equal? (tensor->list (maybe-grad x)) '(2.0 4.0)))

  (test-case "manual SGD step: p -= lr * grad under with-no-grad"
    (define p (requires-grad! (tensor '(1.0 2.0))))
    (~> (* p p) sum backward!)
    (with-no-grad (sub! p (grad p) #:alpha 0.25))
    (check-equal? (tensor->list p) '(0.5 1.0))
    (check-true (requires-grad? p)))

  (test-case "in-place zero!, mul! and copy!"
    (define t (tensor '(1.0 2.0)))
    (mul! t 3)
    (check-equal? (tensor->list t) '(3.0 6.0))
    (zero! t)
    (check-equal? (tensor->list t) '(0.0 0.0))
    (copy! t (tensor '(5.0 7.0)))
    (check-equal? (tensor->list t) '(5.0 7.0))
    (copy! t t)
    (check-equal? (tensor->list t) '(5.0 7.0) "copying a tensor onto itself is the identity")
    (check-exn exn:fail? (lambda () (copy! t (tensor '(1.0 2.0 3.0)))))
    (addcmul! t (tensor '(1.0 2.0)) (tensor '(3.0 4.0)) #:value 0.5)
    (check-equal? (tensor->list t) '(6.5 11.0))
    (addcdiv! t (tensor '(1.0 2.0)) (tensor '(2.0 4.0)) #:value -1.0)
    (check-equal? (tensor->list t) '(6.0 10.5))
    (lerp! t (tensor '(0.0 0.0)) (full 0.5))
    (check-equal? (tensor->list t) '(3.0 5.25))
    (lerp! t t (full 0.25))
    (check-equal? (tensor->list t) '(3.0 5.25) "lerp onto itself is the identity"))

  (define (integer-valued rng . dims)
    (define values (for/list ([_ (in-range (apply * dims))]) (- (random 19 rng) 9)))
    (apply reshape (tensor values #:dtype 'float64) dims))

  (define (gradients-after differentiate! . values)
    (define leaves (map (lambda (v) (requires-grad! (detach v))) values))
    (apply differentiate! leaves)
    (map (lambda (leaf) (tensor->list (grad leaf))) leaves))

  (test-case "B1: a gradient given is the gradient of the weighted sum"
    (define rng (seeded-generator 67 'backward))
    (for ([_ (in-range 20)])
      (define rows (add1 (random 4 rng)))
      (define columns (add1 (random 4 rng)))
      (define a (integer-valued rng rows 3))
      (define b (integer-valued rng 3 columns))
      (define g (integer-valued rng rows columns))
      (define (f a b) (+ (* (@ a b) (@ a b)) (sum b)))
      (check-equal? (gradients-after (lambda (a b) (backward! (f a b) g)) a b)
                    (gradients-after (lambda (a b) (~> (f a b) (* g) sum backward!)) a b))))

  (test-case "B2: a gradient given is the finite difference of the weighted sum"
    (define rng (make-generator 67))
    (for ([_ (in-range 5)])
      (check-true (gradcheck (lambda (a b) (tanh (@ a (exp b))))
                             (list (randn 3 4 #:generator rng) (randn 4 2 #:generator rng))
                             #:pull-back! backward!))))

  (test-case "B3: a retained graph gives the gradient again, and a released one refuses"
    (define g (tensor '(1.0 10.0)))
    (define x (tensor '(1.0 2.0) #:requires-grad? #t))
    (define y (* x x))
    (backward! y g #:retain-graph? #t)
    (check-equal? (tensor->list (grad x)) '(2.0 40.0))
    (backward! y g #:retain-graph? #t)
    (check-equal? (tensor->list (grad x)) '(4.0 80.0))
    (backward! y g)
    (check-equal? (tensor->list (grad x)) '(6.0 120.0))
    (define (check-released differentiate!)
      (define x (tensor '(3.0) #:requires-grad? #t))
      (define y (* x x))
      (differentiate! y)
      (check-exn #rx"^backward!: .*second time" (lambda () (backward! y)))
      (check-equal? (tensor->list (grad x)) '(6.0)))
    (check-released backward!)
    (check-released (lambda (y) (backward! y #:retain-graph? #f)))
    (check-released (lambda (y) (backward! y (tensor '(1.0)))))
    (check-released (lambda (y) (backward! y #f))))

  (test-case "B3: a gradient that reaches a leaf through views alone becomes its gradient's storage"
    (define g (ones 4))
    (define x (tensor '((1.0 2.0) (3.0 4.0)) #:requires-grad? #t))
    (for ([held (in-list '(1.0 2.0 4.0))])
      (backward! (view x -1) g #:retain-graph? #t)
      (check-equal? (tensor->list (grad x)) (make-list 4 held))
      (check-equal? (tensor->list g) (make-list 4 held)))
    (define fresh (tensor '((1.0 2.0) (3.0 4.0)) #:requires-grad? #t))
    (for ([held (in-list '(1.0 2.0 3.0))])
      (backward! (view fresh -1) (ones 4))
      (check-equal? (tensor->list (grad fresh)) (make-list 4 held))))

  (define ((refused-naming? . parts) e)
    (for/and ([part (in-list parts)])
      ((contract-violation? (blamed "autograd-test") (regexp-quote part)) e)))

  (test-case "B4: a gradient missing or of another shape is refused, and no gradient changes"
    (define x (tensor '(1.0 2.0) #:requires-grad? #t))
    (define y (* x x))
    (define one (sum y))
    (define blamed-here? (curry refused-by? "autograd-test"))
    (check-exn (refused-naming? "(2)") (lambda () (backward! y)))
    (check-exn (refused-naming? "(2)") (lambda () (backward! y #f)))
    (check-exn (refused-naming? "(0)") (lambda () (backward! (* 2 (zeros 0 #:requires-grad? #t)))))
    (for ([g (in-list (list (ones 1) (ones) (ones 3) (ones 1 2) (ones 2 1)))])
      (check-exn (refused-naming? "(2)" (format "~a" (shape g))) (lambda () (backward! y g))))
    (check-exn (refused-naming? "()" "(1)") (lambda () (backward! one (ones 1))))
    (check-exn (refused-naming? "()" "(1)") (lambda () (backward! (reshape one 1) (ones))))
    (for ([call (in-list (list (lambda () (backward! y '(1.0 1.0)))
                               (lambda () (backward! one #:retain-graph? 1))))])
      (check-exn (blamed-here? "backward!") call))
    (check-false (has-grad? x))
    (backward! (reshape one 1 1))
    (check-equal? (tensor->list (grad x)) '(2.0 4.0)))

  (test-case "a gradient of another dtype is taken, and gets no gradient itself"
    (for ([g (in-list (list (tensor '(1 10)) (tensor '(1.0 10.0) #:dtype 'float64)
                            (tensor '(1.0 10.0) #:requires-grad? #t)))])
      (define x (tensor '(1.0 2.0) #:requires-grad? #t))
      (backward! (* x x) g)
      (check-equal? (list (dtype (grad x)) (tensor->list (grad x))) '(float32 (2.0 40.0)))
      (check-false (has-grad? g)))))
