#lang racket/base

(module+ test
  (require (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in "private/lightning-fixture.rkt" check-lightning-fixture))

  (define-runtime-path generator "python/lightning_monitors.py")
  (define-runtime-path fixture-path "lightning-monitors.rktd")

  (check-lightning-fixture "monitors-parity-test" "LearningRateMonitor and ThroughputMonitor"
                           generator fixture-path))
