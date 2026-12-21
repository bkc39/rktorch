#lang racket/base

(require (only-in torch flatten item select with-no-grad ~>))

(provide log-batch!)

(define-logger rktorch-step)

(define (log-batch! x)
  (when (log-level? rktorch-step-logger 'debug 'rktorch-step)
    (define host-done (current-inexact-monotonic-milliseconds))
    (with-no-grad (~> x flatten (select 0 0) item))
    (log-message rktorch-step-logger 'debug 'rktorch-step "step"
                 (vector 0 (current-inexact-monotonic-milliseconds) (current-gc-milliseconds)
                         host-done)
                 #f)))
