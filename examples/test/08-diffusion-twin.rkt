#lang racket/base

(module+ test
  (require (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in torch/scribblings/examples/08-diffusion run-example)
           (only-in torch/tests/private/python-env tol)
           (only-in "private/training-twin.rkt" check-twin flat-parameters))

  (define-runtime-path diffusion-twin "../python/08_diffusion.py")

  (define (train-on device)
    (define-values (losses net _device) (run-example #:device device))
    (values losses (flat-parameters net)))
  (check-twin "08_diffusion" diffusion-twin train-on #:tolerance tol))
