#lang racket/base

(module+ test
  (require rackunit
           "../main.rkt"
           "../nn.rkt")

  (test-case "law 25: mse-loss has the bits it had as the mean of a squared difference"
    (manual-seed! 0)
    (for ([dims (in-list '((3) (7) (4 5) (64) (2 3 5) (1000) (33 65)))]
          [before (in-list '(14.292617797851563 3.7647693157196045 8.589323043823242
                             6.6341776847839355 7.831552028656006 10.489818572998047
                             9.559649467468262))])
      (define x (* 3 (apply randn dims)))
      (check-equal? (item (mse-loss x (apply randn dims))) before (format "~a" dims)))
    (define column (randn 4 1))
    (check-equal? (item (mse-loss column (randn 4))) 2.325960159301758))

  (test-case "law 26: autocast takes mse-loss in float32"
    (define x (ones 2 3 #:dtype 'bfloat16))
    (check-equal? (dtype (with-autocast #:device 'cpu (mse-loss x x))) 'float32)
    (check-equal? (dtype (mse-loss x x)) 'bfloat16)))
