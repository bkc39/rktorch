#lang racket/base

(module+ test
  (require rackunit
           (only-in torch/scribblings/common torch-eval))

  (test-case "the training chapter's held-out fit learns the function it was given"
    (dynamic-require '(lib "torch/scribblings/guide/training.scrbl") 'doc)
    (define untrained
      (torch-eval
       '(run-metric (validate (Regression (mlp 4 16 1))
                              (dataloader (tensor-dataset val-xs val-ys) #:batch-size 16)
                              #:logger #f)
                    'val/loss)))
    (define trained (torch-eval '(run-metric held-out 'val/loss)))
    (check-true (< trained (/ untrained 10)) (format "~a -> ~a" untrained trained))
    (check-false (torch-eval '(equal? (tensor->list xs) (tensor->list val-xs))))))
