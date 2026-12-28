#lang racket/base

(module+ test
  (require (only-in rackunit test-case)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin-cases))

  (define ops
    (hash "floor" floor "ceil" ceil "round" round "asin" asin "sign" sign "log1p" log1p
          "isnan" isnan "isinf" isinf "isfinite" isfinite
          "remainder" remainder "bitwise-xor" bitwise-xor
          "logical-and" logical-and "logical-or" logical-or "logical-not" logical-not
          "isclose" isclose "allclose" allclose "equal" equal))

  (cond
    [(not (python-torch-available?))
     (printf "[elementwise-logic-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "an elementwise or logical op is PyTorch's in value, dtype and shape"
       (check-twin-cases (python-check "elementwise_logic.py") ops
                         #:near '("asin" "log1p")))]))
