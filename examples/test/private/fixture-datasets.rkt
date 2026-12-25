#lang racket/base

(require (only-in torch narrow)
         (only-in torch/data/loader tensor-dataset)
         (only-in torch/scribblings/examples/05-mnist [test-accuracy accuracy-of])
         (only-in torch/vision/cifar10 [load-cifar10-fixture cifar10-fixture])
         (only-in torch/vision/mnist [load-mnist-fixture mnist-fixture]))

(provide accuracy-judge
         cifar10-dataset
         load-cifar10
         load-cifar10-fixture
         load-mnist
         load-mnist-fixture
         test-accuracy
         training-rows)

(define accuracy-judge (make-parameter accuracy-of))
(define training-rows (make-parameter #f))

(define (test-accuracy net xs ys)
  ((accuracy-judge) net xs ys))

(define (rows start count . tensors)
  (apply values (for/list ([t (in-list tensors)]) (narrow t 0 start count))))

(define (load-cifar10-fixture)
  (cifar10-fixture))

(define (load-cifar10 [split 'train] #:device [_device #f])
  (define-values (xs ys) (load-cifar10-fixture))
  (case split
    [(train) (rows 0 (or (training-rows) 28) xs ys)]
    [(test) (rows 100 16 xs ys)]))

(define (cifar10-dataset [split 'train] #:device [_device #f])
  (call-with-values (lambda () (load-cifar10 split)) tensor-dataset))

(define (load-mnist-fixture)
  (mnist-fixture))

(define (load-mnist [split 'train])
  (define-values (xs ys) (load-mnist-fixture))
  (case split
    [(train) (rows 0 (or (training-rows) 50) xs ys)]
    [(test) (rows 100 16 xs ys)]))
