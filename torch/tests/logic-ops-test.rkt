#lang racket/base

(module+ test
  (require rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/race-harness.rkt" seeded-generator)
           (only-in "private/tensor-contents.rkt" check-contents contents)
           (only-in "private/within.rkt" bounded-test))

  (define rng (seeded-generator 67 'logic))

  (define (random-integers low high)
    (tensor (for/list ([_ (in-range 24)]) (+ low (random (- high low) rng)))))

  (test-case "G6: xor by the same operand twice is the identity"
    (define a (random-integers -1000 1000))
    (define b (random-integers -1000 1000))
    (check-equal? (contents (bitwise-xor (bitwise-xor a b) b)) (contents a))
    (check-equal? (contents (bitwise-xor 77 (bitwise-xor a 77))) (contents a))
    (check-equal? (tensor->list (bitwise-xor a b))
                  (map bitwise-xor (tensor->list a) (tensor->list b)))
    (define p (> a 0))
    (define q (> b 0))
    (check-equal? (contents (bitwise-xor p q)) (contents (ne p q))))

  (test-case "G6: De Morgan"
    (define a (random-integers -1 2))
    (define b (random-integers -1 2))
    (check-equal? (contents (logical-not (logical-and a b)))
                  (contents (logical-or (logical-not a) (logical-not b))))
    (check-equal? (contents (logical-not (logical-or a b)))
                  (contents (logical-and (logical-not a) (logical-not b))))
    (check-equal? (contents (logical-not a)) (contents (eq a 0))))

  (test-case "G7: equal compares the shape and every value, whatever the dtype"
    (define t (tensor '((1.0 2.0) (3.0 4.0))))
    (check-true (equal t t))
    (check-true (equal t (to t 'float64)))
    (check-true (equal (tensor 1) (tensor 1.0)))
    (check-true (equal (zeros 0 3) (zeros 0 3)))
    (check-false (equal t (+ t 1)))
    (check-false (equal t (view t 4)))
    (check-false (equal (ones 2 2) (ones 2 1)))
    (check-false (equal (zeros 0 3) (zeros 3 0)))
    (define hole (tensor '(1.0 +nan.0)))
    (check-false (equal hole hole)))

  (test-case "G7: allclose is whether isclose holds everywhere"
    (define a (tensor '(1.0 +nan.0) #:dtype 'float64))
    (define b (tensor '(1.0000001 +nan.0) #:dtype 'float64))
    (for* ([rtol (in-list '(0 1/100000 1e-5))] [equal-nan? (in-list '(#t #f))])
      (check-equal? (allclose a b #:rtol rtol #:equal-nan? equal-nan?)
                    (~> (isclose a b #:rtol rtol #:equal-nan? equal-nan?)
                        tensor->list
                        (equal? '(1.0 1.0)))))
    (check-true (allclose (zeros 0) (zeros 0))))

  (test-case "PyTorch's logical and bitwise values"
    (define p (tensor '(0.0 2.0 -1.0 0.0)))
    (define q (tensor '(1.0 3.0 0.0 0.0)))
    (define j (tensor '(5 6 -1)))
    (define k (tensor '(3 3 3)))
    (check-contents (logical-and p q) '(bool (4) (0.0 1.0 0.0 0.0)))
    (check-contents (logical-or p q) '(bool (4) (1.0 1.0 1.0 0.0)))
    (check-contents (logical-not p) '(bool (4) (1.0 0.0 0.0 1.0)))
    (check-contents (bitwise-xor j k) '(int64 (3) (6 5 -4)))
    (check-contents (bitwise-xor j 3) '(int64 (3) (6 5 -4)))
    (check-contents (bitwise-xor 12 j) '(int64 (3) (9 10 -13)))
    (check-contents (bitwise-xor (gt p 0) (gt q 0)) '(bool (4) (1.0 0.0 0.0 0.0))))

  (define check-close
    (make-keyword-procedure
     (lambda (kws vals a b expected)
       (define one (tensor a #:dtype 'float64))
       (define other (tensor b #:dtype 'float64))
       (check-equal? (contents (keyword-apply isclose kws vals (list one other)))
                     (contents (tensor expected)))
       (check-eq? (keyword-apply allclose kws vals (list one other)) (andmap values expected)))))

  (test-case "PyTorch's closeness, an infinite tolerance included"
    (check-close '(0.0 0.0) '(1e-9 1e-7) '(#t #f))
    (check-close '(1.0 1.0) '(1.000005 1.00002) '(#t #f))
    (check-close '(0.0 0.0) '(0.5 1.5) '(#t #f) #:atol 1)
    (check-close '(2.0 1.0) '(1.0 2.0) '(#f #t) #:rtol 1/2)
    (check-close '(+nan.0 +nan.0) '(+nan.0 1.0) '(#f #f))
    (check-close '(+nan.0 +nan.0) '(+nan.0 1.0) '(#t #f) #:equal-nan? #t)
    (check-close '(0.0 1.0 +inf.0) '(5.0 -1e300 1.0) '(#t #t #f) #:atol +inf.0)
    (check-close '(1.0 1.0) '(2.0 0.0) '(#t #f) #:rtol +inf.0))

  (test-case "G9: on exact integers bitwise-xor is racket's"
    (check-equal? (bitwise-xor) 0)
    (check-equal? (bitwise-xor 5) 5)
    (check-equal? (bitwise-xor 1 2 4) 7)
    (check-equal? (bitwise-xor (expt 2 70) 1) (+ (expt 2 70) 1)))

  (define i (tensor '(1 2)))
  (define x (tensor '(1.0 2.0)))

  (define refusals
    `((bitwise-xor ,(lambda () (bitwise-xor x i)) ,(lambda () (bitwise-xor i x))
                   ,(lambda () (bitwise-xor i 1.0)) ,(lambda () (bitwise-xor 1 x))
                   ,(lambda () (bitwise-xor i)) ,(lambda () (bitwise-xor i i i))
                   ,(lambda () (bitwise-xor i (expt 2 63))) ,(lambda () (bitwise-xor 1.0 2)))
      (isclose ,(lambda () (isclose x i)) ,(lambda () (isclose x x #:rtol -1e-5))
               ,(lambda () (isclose x x #:atol +nan.0)) ,(lambda () (isclose x 1.0)))
      (allclose ,(lambda () (allclose x (to x 'float64))) ,(lambda () (allclose x x #:atol -1)))
      (equal ,(lambda () (equal x 1.0)))
      (logical-and ,(lambda () (logical-and x 1)))
      (logical-or ,(lambda () (logical-or #t x)))
      (logical-not ,(lambda () (logical-not #f)))))

  (test-case "G13: what an op cannot take is refused, blaming the caller"
    (check-refusals "logic-ops-test" refusals))

  (define binary
    (list logical-and logical-or isclose allclose equal bitwise-xor
          (lambda (a _b) (logical-not a))
          (lambda (a _b) (bitwise-xor a 3))
          (lambda (_a b) (bitwise-xor 3 b))))

  (for ([(f position) (in-indexed binary)])
    (bounded-test (format "G16: a thousand calls leave nothing, case ~a" position)
      (define t (tensor '((1 2) (3 4))))
      (check-nothing-stays 1000 65536 (lambda () (f t t)))
      (check-equal? (shape t) '(2 2)))))
