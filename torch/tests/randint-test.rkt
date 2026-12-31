#lang racket/base

(module+ test
  (require (only-in racket/list remove-duplicates)
           (only-in racket/match match-define)
           rackunit
           "../main.rkt"
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/tensor-contents.rkt" contents)
           (only-in "private/within.rkt" bounded-test))

  (define (seeded seed . arguments)
    (manual-seed! seed)
    (contents (apply randint arguments)))

  (test-case "R1: the draws cover the range, and stay within it"
    (manual-seed! 1)
    (for ([low (in-list '(0 -2 1000000))])
      (define drawn (tensor->list (randint low (+ low 5) '(1000))))
      (check-equal? (sort (remove-duplicates drawn) <)
                    (for/list ([i (in-range 5)]) (+ low i))))
    (check-equal? (tensor->list (randint 1 '(4))) '(0 0 0 0)))

  (test-case "R1: int64 unless a dtype is given, at any size"
    (define scalar (randint 9 '()))
    (check-equal? (dtype scalar) 'int64)
    (check-equal? (shape scalar) '())
    (check-equal? (shape (randint 0 3 '(2 0))) '(2 0))
    (for ([d (in-list '(bool uint8 int8 int16 int32 int64 float16 bfloat16 float32 float64))])
      (define t (randint 2 '(50) #:dtype d))
      (check-equal? (dtype t) d)
      (define drawn (tensor->list (if (eq? d 'bool) (to t 'uint8) t)))
      (check-equal? (~> (map inexact->exact drawn) remove-duplicates (sort <)) '(0 1)))
    (check-true (requires-grad? (randint 5 '(2) #:dtype 'float32 #:requires-grad? #t))))

  (test-case "R1: every integer dtype's own bounds are taken"
    (for ([row (in-list '((uint8 0 256) (int8 -128 128) (int16 -32768 32768)
                          (bool 0 2) (float16 -65504 65505)))])
      (match-define (list d low high) row)
      (check-equal? (shape (randint low high '(3) #:dtype d)) '(3)))
    (check-equal? (shape (randint (- (expt 2 63)) (sub1 (expt 2 63)) '(3))) '(3)))

  (test-case "R1: a seed gives one result, and a generator leaves the global stream alone"
    (check-equal? (seeded 5 100 '(6)) (seeded 5 100 '(6)))
    (define (drawn) (tensor->list (randint 1000 '(8) #:generator (make-generator 9))))
    (check-equal? (drawn) (drawn))
    (manual-seed! 2)
    (define alone (tensor->list (randint 1000 '(8))))
    (manual-seed! 2)
    (void (drawn))
    (check-equal? (tensor->list (randint 1000 '(8))) alone))

  (test-case "R2: PyTorch's draws for a seed"
    (check-equal? (seeded 0 5 '(3)) '(int64 (3) (4 4 3)))
    (check-equal? (contents (randint 2 5 '(3))) '(int64 (3) (2 3 2)))
    (check-equal? (seeded 0 2 5 '(3)) '(int64 (3) (4 2 4)))
    (check-equal? (contents (randint 0 100 '(4) #:generator (make-generator 3)))
                  '(int64 (4) (86 48 37 67))))

  (test-case "R3: an empty range, or a bound the dtype has no room for, blames the caller"
    (check-refusals
     "randint-test"
     `((randint ,(lambda () (randint 5 5 '(2))) ,(lambda () (randint 5 5 '(0)))
                ,(lambda () (randint 0 '(2))) ,(lambda () (randint 3 1 '(2)))
                ,(lambda () (randint 257 '(2) #:dtype 'uint8))
                ,(lambda () (randint -1 5 '(2) #:dtype 'uint8))
                ,(lambda () (randint 3 '(2) #:dtype 'bool))
                ,(lambda () (randint 65506 '(2) #:dtype 'float16))
                ,(lambda () (randint 2049 2050 '(5) #:dtype 'bfloat16))
                ,(lambda () (randint -2050 -2049 '(5) #:dtype 'bfloat16))
                ,(lambda () (randint 33685504 33685505 '(1) #:dtype 'bfloat16))
                ,(lambda () (randint 4097 4098 '(5) #:dtype 'float16))
                ,(lambda () (randint 33554433 33554434 '(5) #:dtype 'float32))
                ,(lambda () (randint 5.0 '(2))) ,(lambda () (randint 0 5.0 '(2)))
                ,(lambda () (randint 5 2)) ,(lambda () (randint 0 5 2))
                ,(lambda () (randint 5 '(-1))) ,(lambda () (randint (expt 2 63) '(1)))
                ,(lambda () (randint 5 (list (expt 2 63))))
                ,(lambda () (randint 5 '(2) #:requires-grad? #t))
                ,(lambda () (randint 5 '(2) #:device 'mps #:generator (make-generator 0)))))))

  (test-case "R3: the message tells an empty range from a dtype too narrow"
    (check-exn #rx"3 is not less than 3" (lambda () (randint 3 3 '(2))))
    (check-exn #rx"a uint8 tensor does not hold every integer from 0 up to 256"
               (lambda () (randint 257 '(2) #:dtype 'uint8)))
    (check-exn #rx"rounded to bfloat16, nothing is left of the range from 2049 up to 2049"
               (lambda () (randint 2049 2050 '(2) #:dtype 'bfloat16))))

  (test-case "R3: a range that keeps an end once rounded is taken"
    (check-equal? (tensor->list (randint 2048 2050 '(3) #:dtype 'bfloat16)) '(2048.0 2048.0 2048.0))
    (check-equal? (tensor->list (randint 2049 2050 '(2) #:dtype 'float32)) '(2049.0 2049.0)))

  (bounded-test "R4: a thousand calls leave nothing"
    (check-nothing-stays 1000 65536 (lambda () (randint 9 '(4 4))))))
