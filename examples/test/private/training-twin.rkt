#lang racket/base

(require (only-in torch cat cuda-available? reshape)
         (only-in torch/nn parameters)
         (only-in torch/tests/private/python-env
                  check-training-twin python-cuda-available?
                  python-torch-available?))

(provide batch-norm-tolerance
         check-twin
         flat-parameters)

(define batch-norm-tolerance 5e-4)

(define (flat-parameters . nets)
  (cat (for*/list ([net (in-list nets)]
                   [p (in-list (parameters net))])
         (reshape p -1))))

(define (check-twin label twin train-on
                    #:tolerance tolerance
                    #:mean-tolerance [mean-tolerance #f])
  (define (check-on device tolerance)
    (check-training-twin label twin train-on device tolerance
                         #:mean-tolerance mean-tolerance))
  (cond
    [(not (python-torch-available?))
     (printf "[~a] parity skipped: python3 `torch` not available\n" label)]
    [else
     (check-on 'cpu tolerance)
     (when (and (cuda-available?) (python-cuda-available?))
       (check-on 'cuda 5e-3))]))
