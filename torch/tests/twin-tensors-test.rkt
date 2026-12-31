#lang racket/base

(module+ test
  (require (only-in racket/contract/base -> any contract)
           rackunit
           "../main.rkt"
           (only-in "private/twin-tensors.rkt" check-twin-cases))

  (define refused-case
    (hash 'inputs (hash)
          'cases (list (hash 'op "op" 'args '() 'opts (hash) 'result "refused"))))

  (define (check-refusal op)
    (parameterize ([current-check-handler raise])
      (check-twin-cases refused-case (hash "op" op) #:near '())))

  (test-case "a refusal is the caller's blame or libtorch's error, not a fault inside torch"
    (define inverse (contract (-> tensor? any) linalg-inv 'torch "linalg-ops-parity-test.rkt"))
    (for ([refusal (in-list (list (lambda () (linalg-inv (zeros 2 2)))
                                  (lambda () (inverse 'x))))])
      (check-not-exn (lambda () (check-refusal refusal))))
    (for ([fault (in-list (list (lambda () (raise-argument-error 'exact-floor "rational?" +inf.0))
                                (lambda () (error 'pad "no such mode"))
                                (lambda () (linalg-inv 'x))
                                void))])
      (check-exn exn:test:check? (lambda () (check-refusal fault))))))
