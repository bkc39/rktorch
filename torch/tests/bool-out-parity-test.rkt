#lang racket/base

(module+ test
  (require (only-in rackunit check-equal? check-exn check-true test-case with-check-info)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" twin-inputs))

  (define ops
    (hash "eq" (lambda (t) (eq t 1))
          "ne" (lambda (t) (ne t 1))
          "lt" (lambda (t) (< t 1))
          "le" (lambda (t) (<= t 1))
          "gt" (lambda (t) (> t 1))
          "ge" (lambda (t) (>= t 1))
          "isnan" isnan
          "isfinite" isfinite
          "logical-not" logical-not
          "any" tensor-any
          "all" all
          "flipped" (lambda (t) (transpose (> t 0) -2 -1))
          "last" (lambda (t) (select (> t 0) -1 -1))))

  (cond
    [(not (python-torch-available?))
     (printf "[bool-out-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "tensor->list and item of a bool tensor are PyTorch's tolist() and item()"
       (define twin (python-check "bool_out.py"))
       (define inputs (twin-inputs twin))
       (define rows (hash-ref twin 'rows))
       (check-true (< 70 (length rows)))
       (for ([row (in-list rows)])
         (define b ((hash-ref ops (hash-ref row 'op)) (hash-ref inputs (hash-ref row 'input))))
         (define one (hash-ref row 'item))
         (with-check-info (['row row])
           (check-equal? (tensor->list b) (hash-ref row 'tolist))
           (if (equal? one "refused")
               (check-exn exn:fail? (lambda () (item b)))
               (check-equal? (item b) one)))))]))
