#lang racket/base

(module+ test
  (require (only-in ffi/vector f32vector->list f32vector?)
           (only-in racket/list make-list)
           (only-in rackunit
                    check-equal? check-eq? check-exn check-false check-pred check-true test-case)
           (only-in "../foreign/ops.rkt" dtype-symbols)
           "../main.rkt"
           (only-in "private/tensor-contents.rkt" contents))

  (define m (tensor '((1.0 +nan.0) (-2.0 3.0) (+inf.0 0.0))))

  (test-case "item of a bool tensor of one element is a boolean at every rank"
    (for* ([rank (in-range 4)] [truth (in-list '(#t #f))])
      (define dims (make-list rank 1))
      (check-eq? (item (full truth dims)) truth)
      (check-eq? (item (> (full (if truth 2.0 0.5) dims) 1)) truth)))

  (test-case "a reduced or viewed element reads as a boolean"
    (check-eq? (if (item (tensor-any (zeros 3))) 'some 'none) 'none)
    (check-eq? (if (item (tensor-any (tensor '(0 0 1)))) 'some 'none) 'some)
    (check-false (item (all (> m 0))))
    (check-true (item (all (> (abs (tensor '(1 -2))) 0))))
    (check-true (item (select (select (isnan m) 0 0) 0 1)))
    (check-false (item (narrow (narrow (isfinite m) 0 2 1) 1 0 1)))
    (check-true (ref (isnan m) 0 1))
    (check-false (ref (isnan m) 0 0)))

  (test-case "tensor->list of a bool tensor lists booleans, flat, at every rank"
    (define flags '(#t #f #f #t #t #f #t #f))
    (define b (tensor flags))
    (check-equal? (tensor->list (tensor #t)) '(#t))
    (check-equal? (tensor->list b) flags)
    (check-equal? (tensor->list (view b 2 4)) flags)
    (check-equal? (tensor->list (view b 2 2 2)) flags)
    (check-equal? (tensor->list (logical-not b)) (map not flags))
    (check-equal? (tensor->list (zeros 0 #:dtype 'bool)) '())
    (check-equal? (tensor->list (zeros 2 0 3 #:dtype 'bool)) '()))

  (test-case "comparisons and predicates list booleans, through a view too"
    (check-equal? (tensor->list (isnan m)) '(#f #t #f #f #f #f))
    (check-equal? (tensor->list (isfinite m)) '(#t #f #t #t #f #t))
    (check-equal? (tensor->list (> m 0)) '(#t #f #f #t #t #f))
    (check-equal? (tensor->list (transpose (> m 0) 0 1)) '(#t #f #t #f #t #f))
    (check-equal? (tensor->list (select (> m 0) 1 1)) '(#f #t #f))
    (check-equal? (tensor->list (ref (> m 0) (:: 0 #f 2))) '(#t #f #t #f)))

  (test-case "in-flattened-tensor yields booleans from a bool tensor"
    (check-equal? (for/list ([x (in-flattened-tensor (> m 0))]) x) '(#t #f #f #t #t #f)))

  (test-case "tensor of the booleans read back is the bool tensor"
    (for ([b (in-list (list (isnan m) (> m 0) (view (> m 0) 6)))])
      (check-equal? (contents (apply reshape (tensor (tensor->list b)) (shape b))) (contents b)))
    (check-equal? (contents (tensor (item (tensor #f)))) '(bool () (#f))))

  (test-case "tensor->vector of a bool tensor stays numeric"
    (define v (tensor->vector (tensor '(#t #f))))
    (check-pred f32vector? v)
    (check-equal? (f32vector->list v) '(1.0 0.0)))

  (test-case "every other dtype still reads as numbers"
    (for ([d (in-list (remq 'bool dtype-symbols))])
      (define one (if (memq d '(float16 bfloat16 float32 float64)) 1.0 1))
      (check-equal? (item (ones '(1 1) #:dtype d)) one)
      (check-equal? (tensor->list (ones 2 #:dtype d)) (list one one)))
    (check-equal? (item (tensor-any (zeros 2 #:dtype 'uint8))) 0)
    (check-equal? (item (sum (tensor '(#t #f #t)))) 2))

  (test-case "item of any other count of elements is refused"
    (check-exn exn:fail? (lambda () (item (tensor '(#t #f)))))
    (check-exn exn:fail? (lambda () (item (zeros 0 #:dtype 'bool))))))
