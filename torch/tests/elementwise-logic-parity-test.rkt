#lang racket/base

(module+ test
  (require (only-in racket/match match)
           (only-in rackunit check-exn test-case with-check-info)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin twin-tensor))

  (define ops
    (hash "floor" floor "ceil" ceil "round" round "asin" asin "sign" sign "log1p" log1p
          "isnan" isnan "isinf" isinf "isfinite" isfinite
          "remainder" remainder "bitwise-xor" bitwise-xor
          "logical-and" logical-and "logical-or" logical-or "logical-not" logical-not
          "isclose" isclose "allclose" allclose "equal" equal))

  (define transcendental '("asin" "log1p"))

  (define (check-case row inputs)
    (define op (hash-ref row 'op))
    (define arguments
      (for/list ([a (in-list (hash-ref row 'args))])
        (hash-ref inputs a (lambda () (string->number a)))))
    (define options
      (for/list ([(name v) (in-hash (hash-ref row 'opts))])
        (cons (string->keyword (symbol->string name))
              (if (string? v) (string->number v) v))))
    (define sorted (sort options keyword<? #:key car))
    (define (ours)
      (keyword-apply (hash-ref ops op) (map car sorted) (map cdr sorted) arguments))
    (with-check-info (['case (hash-remove row 'result)])
      (match (hash-ref row 'result)
        ["refused" (check-exn exn:fail? ours)]
        [(list want)
         (define got (ours))
         (check-twin (if (boolean? got) (tensor got) got) want
                     #:ulps (if (member op transcendental) 4 0))])))

  (cond
    [(not (python-torch-available?))
     (printf "[elementwise-logic-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define j (python-check "elementwise_logic.py"))
     (define inputs
       (for/hash ([(name t) (in-hash (hash-ref j 'inputs))])
         (values (symbol->string name) (twin-tensor t))))
     (test-case "an elementwise or logical op is PyTorch's in value, dtype and shape"
       (for ([row (in-list (hash-ref j 'cases))])
         (check-case row inputs)))]))
