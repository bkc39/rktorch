#lang racket/base

(module+ test
  (require (only-in rackunit with-check-info)
           (only-in "../main.rkt" maximum minimum)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin twin-tensor))

  (define (check-case j)
    (define a (twin-tensor (hash-ref j 'a)))
    (define b (twin-tensor (hash-ref j 'b)))
    (for ([op (in-list (list maximum minimum))]
          [key (in-list '(maximum minimum))])
      (with-check-info (['op key] ['case (hash-ref j 'name)])
        (check-twin (op a b) (hash-ref j key)))))

  (cond
    [(not (python-torch-available?))
     (printf "[maximum-minimum-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (for ([j (in-list (python-check "maximum_minimum.py"))])
       (check-case j))]))
