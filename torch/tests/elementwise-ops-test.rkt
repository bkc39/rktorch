#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/list range remove*)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/gradcheck.rkt" gradcheck)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" contents integers)
           (only-in "private/within.rkt" bounded-test))

  (define edges '(-inf.0 -2.5 -1.5 -0.5 -0.0 0.0 0.5 1.5 2.5 3.7 +inf.0 +nan.0))

  (define roundings (list floor ceil round))

  (test-case "E5: the quotient rounded down and the remainder make the dividend"
    (define dividends (range -9 10))
    (define divisors (remove* '(0) (range -5 6)))
    (for ([b (in-list divisors)])
      (define rest (tensor->list (remainder (tensor dividends) b)))
      (check-equal? (tensor->list (remainder (tensor dividends) (tensor (list b)))) rest)
      (for ([a (in-list dividends)] [r (in-list rest)])
        (check-equal? (+ (* b (floor (/ a b))) r) a (format "~a by ~a" a b))
        (check-true (or (zero? r) (eq? (negative? r) (negative? b)))
                    (format "~a by ~a" a b))
        (check-equal? (item (remainder a (tensor b))) r))))

  (test-case "E8: floor, ceil and round are idempotent and keep integers"
    (for ([f (in-list roundings)])
      (define once (f (tensor edges #:dtype 'float64)))
      (check-equal? (contents (f once)) (contents once))
      (define whole (integers 2 3))
      (check-equal? (contents (f whole)) (contents whole))))

  (test-case "E8: round takes a half to the even neighbour, as racket's does"
    (define halves '(-2.5 -1.5 -0.5 0.5 1.5 2.5 3.5))
    (check-equal? (tensor->list (round (tensor halves))) (map round halves))
    (check-equal? (tensor->list (round (tensor '(0.125 12.5) #:dtype 'float64) #:decimals 2))
                  '(0.12 12.5))
    (check-equal? (tensor->list (round (tensor '(125.0 -14.0)) #:decimals -1)) '(120.0 -10.0)))

  (test-case "E8: floor, ceil and sign are racket's, element by element"
    (define reals '(-2.5 -0.5 0.5 3.7))
    (check-equal? (tensor->list (floor (tensor reals #:dtype 'float64))) (map floor reals))
    (check-equal? (tensor->list (ceil (tensor reals #:dtype 'float64))) (map ceiling reals))
    (check-equal? (tensor->list (sign (tensor '(-3 0 5)))) '(-1 0 1)))

  (test-case "an element is finite, infinite or no number"
    (define t (tensor edges))
    (define counts
      (for/list ([f (in-list (list isfinite isinf isnan))])
        (check-eq? (dtype (f t)) 'bool)
        (item (sum (f t)))))
    (check-equal? counts '(9 2 1)))

  (test-case "E9: on plain values floor, round, asin and remainder are racket's"
    (check-equal? (floor -7/2) -4)
    (check-equal? (round 7/2) 4)
    (check-equal? (asin 0) 0)
    (check-equal? (remainder -7 3) -1)
    (check-equal? (remainder (expt 2 70) 7) 2))

  (define refused (curry refused-by? "elementwise-ops-test"))

  (define whole (tensor '(1 2)))

  (define refusals
    `((round ,(lambda () (round whole #:decimals 1)) ,(lambda () (round 2.5 #:decimals 0))
             ,(lambda () (round (tensor 1.0) #:decimals 1.0)))
      (floor ,(lambda () (floor "2")) ,(lambda () (floor 1+2i)))
      (remainder ,(lambda () (remainder 2.5 1)) ,(lambda () (remainder whole (expt 2 63)))
                 ,(lambda () (remainder whole "2")))
      (ceil ,(lambda () (ceil 2.5)))
      (log1p ,(lambda () (log1p 1.0)))
      (isnan ,(lambda () (isnan 1.0)))))

  (test-case "E13: what an op cannot take is refused, blaming the caller"
    (for ([row (in-list refusals)])
      (match-define (cons name calls) row)
      (for ([(call position) (in-indexed calls)])
        (check-exn (refused (symbol->string name)) call (format "~a, case ~a" name position)))))

  (test-case "E14: gradients agree with finite differences"
    (define a (tensor '(0.3 -0.7 0.55) #:dtype 'float64))
    (define b (tensor '(0.21 0.4 -0.17) #:dtype 'float64))
    (check-true (gradcheck asin (list a)))
    (check-true (gradcheck log1p (list a)))
    (check-true (gradcheck remainder (list a b)))
    (check-true (gradcheck (lambda (a) (remainder a 0.21)) (list a)))
    (check-true (gradcheck (lambda (b) (remainder 0.9 b)) (list b))))

  (test-case "E15: a step has a gradient of zero"
    (for ([f (in-list (cons sign roundings))])
      (define x (tensor '(0.3 1.5 -2.7) #:requires-grad? #t))
      (backward! (sum (f x)))
      (check-equal? (tensor->list (grad x)) '(0.0 0.0 0.0))))

  (bounded-test "E16: a thousand calls leave nothing"
    (define x (ones 4 4))
    (for ([f (in-list (list floor ceil round asin sign log1p isnan isinf isfinite
                            (lambda (x) (round x #:decimals 1))
                            (lambda (x) (remainder x x))
                            (lambda (x) (remainder x 2))
                            (lambda (x) (remainder 2 x))))])
      (check-nothing-stays 1000 65536 (lambda () (f x))))
    (check-equal? (shape x) '(4 4))))
