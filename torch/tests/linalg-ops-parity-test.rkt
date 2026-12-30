#lang racket/base

(module+ test
  (require (only-in rackunit test-case)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin-cases))

  (define (singular-values a)
    (define-values (_u s _vh) (linalg-svd a))
    s)

  (define (rebuilt a)
    (define-values (u s vh) (linalg-svd a #:full-matrices? #f))
    (@ (* u (unsqueeze s -2)) vh))

  (define ops
    (hash "bmm" bmm
          "outer" outer
          "linalg-cross" linalg-cross
          "linalg-det" linalg-det
          "linalg-inv" linalg-inv
          "linalg-solve" linalg-solve
          "singular-values" singular-values
          "rebuilt" rebuilt
          "einsum" einsum))

  (cond
    [(not (python-torch-available?))
     (printf "[linalg-ops-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "linear algebra has PyTorch's values, dtypes, shapes and refusals"
       (check-twin-cases
        (python-check "linalg_ops.py") ops
        #:near '("bmm" "einsum")
        #:solved '("linalg-det" "linalg-inv" "linalg-solve" "singular-values" "rebuilt")))]))
