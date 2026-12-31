#lang racket/base

(require (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in torch/tests/private/python-env python-result python-torch-available?))

(provide twin-results)

(define-runtime-path twins "../../python/tutorials")

(define (twin-results name)
  (cond
    [(python-torch-available?)
     (python-result (build-path twins (string-append name ".py")))]
    [else
     (printf "[tutorials/~a] parity skipped: python3 `torch` not available\n" name)
     (hasheq)]))
