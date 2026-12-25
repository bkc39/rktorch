#lang racket/base

(require (only-in torch cat cuda-available? reshape)
         (only-in torch/nn parameters)
         (only-in torch/tests/private/python-env
                  check-training-twin python-cuda-available?
                  python-torch-available?))

(provide check-twin
         flat-parameters)

(define (flat-parameters . nets)
  (cat (for*/list ([net (in-list nets)]
                   [p (in-list (parameters net))])
         (reshape p -1))))

(define (check-twin label twin train-on #:tolerance tolerance)
  (cond
    [(not (python-torch-available?))
     (printf "[~a] parity skipped: python3 `torch` not available\n" label)]
    [else
     (check-training-twin label twin train-on 'cpu tolerance)
     (when (and (cuda-available?) (python-cuda-available?))
       (check-training-twin label twin train-on 'cuda 5e-3))]))
