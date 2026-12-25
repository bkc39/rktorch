#lang racket/base

(module+ test
  (require (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in "private/lightning-fixture.rkt" check-lightning-fixture))

  (define-runtime-path generator "python/lightning_weights.py")
  (define-runtime-path fixture-path "lightning-weights.rktd")

  (check-lightning-fixture "weights-parity-test" "the weight callbacks" generator fixture-path))
