#lang racket/base

(module+ test
  (require (only-in racket/list range)
           rackunit
           "../main.rkt"
           "../nn.rkt"
           (only-in "private/blame.rkt" check-refusals)
           (only-in "private/tensor-contents.rkt" check-contents contents integers))

  (define (reals . dims)
    (to (apply integers dims) 'float32))

  (define image (reals 2 3 5 4))

  (define check-avg-pool
    (make-keyword-procedure
     (lambda (kws vals kernel-size)
       (define layer (keyword-apply AvgPool2d kws vals (list kernel-size)))
       (check-equal? (contents (layer image))
                     (contents (keyword-apply avg-pool2d kws vals (list image kernel-size)))))))

  (test-case "law 34: AvgPool2d is avg-pool2d, for each option"
    (check-avg-pool 2)
    (check-avg-pool '(2 1))
    (check-avg-pool 2 #:stride 1)
    (check-avg-pool 3 #:stride '(2 1) #:padding 1)
    (check-avg-pool 3 #:padding '(1 0) #:count-include-pad? #f)
    (check-avg-pool 4 #:padding '(1 2))
    (check-avg-pool '(2 4) #:padding '(1 2))
    (check-avg-pool 1)
    (check-avg-pool 2 #:stride 3 #:ceil-mode? #t)
    (check-avg-pool 2 #:divisor-override 3))

  (test-case "law 34: AvgPool2d's values, option by option"
    (define square (tensor `((,(range 1.0 4.0) ,(range 4.0 7.0) ,(range 7.0 10.0)))))
    (define (check-pooled layer dims expected)
      (check-contents (layer square) (list 'float32 (cons 1 dims) expected)))
    (check-pooled (AvgPool2d 2) '(1 1) '(3.0))
    (check-pooled (AvgPool2d 2 #:stride 1) '(2 2) '(3.0 4.0 6.0 7.0))
    (check-pooled (AvgPool2d 2 #:padding 1) '(2 2) '(0.25 1.25 2.75 7.0))
    (check-pooled (AvgPool2d 2 #:padding 1 #:count-include-pad? #f) '(2 2) '(1.0 2.5 5.5 7.0))
    (check-pooled (AvgPool2d 2 #:ceil-mode? #t) '(2 2) '(3.0 4.5 7.5 9.0))
    (check-pooled (AvgPool2d 2 #:divisor-override 2) '(1 1) '(6.0)))

  (test-case "law 35: AdaptiveAvgPool2d is adaptive-avg-pool2d, and a #f keeps a length"
    (for ([size (in-list '(1 2 (2 3) (#f 2) (3 #f) (#f #f)))])
      (check-equal? (contents ((AdaptiveAvgPool2d size) image))
                    (contents (adaptive-avg-pool2d image size))))
    (check-within (contents ((AdaptiveAvgPool2d 1) image))
                  (contents (mean image '(2 3) #:keepdim? #t))
                  1e-5)
    (check-equal? (contents ((AdaptiveAvgPool2d '(5 4)) image)) (contents image))
    (check-contents ((AdaptiveAvgPool2d '(#f 2)) (+ 1 (reals 1 4 4)))
                    '(float32 (1 4 2) (1.5 3.5 5.5 7.5 9.5 11.5 13.5 15.5)))
    (check-equal? (shape ((AdaptiveAvgPool2d 0) image)) '(2 3 0 0)))

  (test-case "law 34: a pool layer has no state, draws nothing and has one behaviour"
    (for ([make (in-list (list (lambda () (AvgPool2d 2)) (lambda () (AdaptiveAvgPool2d 1))))])
      (manual-seed! 0)
      (define expected (item (randn 1)))
      (manual-seed! 0)
      (define layer (make))
      (define trained (contents (layer image)))
      (check-equal? (item (randn 1)) expected)
      (check-equal? (parameters layer) '())
      (check-equal? (state-dict layer) '())
      (eval! layer)
      (check-equal? (contents (layer image)) trained)
      (check-eq? (to layer 'cpu) layer)
      (check-equal? (contents (layer image)) trained)))

  (test-case "each predicate knows its own layer"
    (check-equal? (map avg-pool2d? (list (AvgPool2d 2) (AdaptiveAvgPool2d 1) (MaxPool2d 2)))
                  '(#t #f #f))
    (check-equal? (map adaptive-avg-pool2d? (list (AvgPool2d 2) (AdaptiveAvgPool2d 1) 1))
                  '(#f #t #f)))

  (test-case "law 43: a constructor refuses a size it cannot use, blaming the caller"
    (check-refusals
     "pool-layers-test"
     `((AvgPool2d ,(lambda () (AvgPool2d 0))
                  ,(lambda () (AvgPool2d 2 #:stride 0))
                  ,(lambda () (AvgPool2d 2 #:padding -1))
                  ,(lambda () (AvgPool2d 2 #:padding 2))
                  ,(lambda () (AvgPool2d 1 #:padding 1))
                  ,(lambda () (AvgPool2d 3 #:padding '(0 2)))
                  ,(lambda () (AvgPool2d '(2 4) #:padding 2))
                  ,(lambda () (AvgPool2d '(2 4) #:padding '(2 1)))
                  ,(lambda () (AvgPool2d 2 #:divisor-override 0))
                  ,(lambda () (AvgPool2d 2 #:divisor-override (expt 2 63))))
       (AdaptiveAvgPool2d ,(lambda () (AdaptiveAvgPool2d #f))
                          ,(lambda () (AdaptiveAvgPool2d -1))
                          ,(lambda () (AdaptiveAvgPool2d '(2)))))))

  (test-case "a pool layer refuses an input that is no tensor, blaming the caller"
    (check-refusals "caller"
                    `((AvgPool2d ,(lambda () ((AvgPool2d 2) 5)))
                      (AdaptiveAvgPool2d ,(lambda () ((AdaptiveAvgPool2d 2) 5)))))))
