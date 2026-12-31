#lang racket/base

(require (only-in racket/runtime-path #%datum define-runtime-path)
         (only-in rackunit check-equal? test-case)
         (only-in torch/tests/private/python-env python-result python-torch-available?))

(provide check-twin)

(define-runtime-path twins "../../python/tutorials")

(define (twin-results name)
  (cond
    [(python-torch-available?)
     (python-result (build-path twins (string-append name ".py")))]
    [else
     (printf "[tutorials/~a] parity skipped: python3 `torch` not available\n" name)
     #f]))

(define (sorted-keys results)
  (sort (hash-keys results) symbol<?))

(define (check-same-results results twin check-result)
  (check-equal? (sorted-keys results) (sorted-keys twin))
  (for ([(key expected) (in-hash twin)])
    (check-result key (hash-ref results key) expected)))

(define (check-twin name results check-result)
  (define twin (twin-results name))
  (when twin
    (test-case (string-append name ": the results are the twin's")
      (check-same-results results twin check-result))))

(module+ test
  (require (only-in rackunit check-exn check-not-exn exn:test:check?))

  (define (compare twin)
    (check-same-results (hasheq 'loss 1.0 'accuracy 0.5) twin
                        (lambda (_key actual expected) (check-equal? actual expected))))

  (test-case "a renamed, missing, extra or different result fails"
    (check-not-exn (lambda () (compare (hasheq 'loss 1.0 'accuracy 0.5))))
    (for ([twin (in-list (list (hasheq 'losses 1.0 'accuracy 0.5)
                               (hasheq 'loss 1.0)
                               (hasheq 'loss 1.0 'accuracy 0.5 'extra 0)
                               (hasheq 'loss 2.0 'accuracy 0.5)))])
      (check-exn exn:test:check? (lambda () (compare twin))))))
