#lang racket/base

(module+ test
  (require (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in "private/lightning-fixture.rkt" check-lightning-fixture))

  (define-runtime-path generator "python/lightning_stopping.py")
  (define-runtime-path fixture-path "lightning-stopping.rktd")

  (check-lightning-fixture "stopping-parity-test" "the stopping callbacks" generator fixture-path))
