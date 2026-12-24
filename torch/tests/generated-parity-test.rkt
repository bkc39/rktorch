#lang racket/base

(module+ test
  (require (only-in racket/list list-set)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "private/parity-battery.rkt" answered-battery battery-bases trial-reply)
           (only-in "private/parity-manifest.rkt" argument entry find-entry)
           (only-in "private/parity-oracle.rkt" answer-weak call-with-oracle)
           (only-in "private/parity-report.rkt" findings summary)
           (only-in "private/parity-tables.rkt" bound-ops read-tables tables tables-for)
           (only-in "private/python-env.rkt" python-torch-available?))

  (define-runtime-path generated-rkt "../generated.rkt")

  (define (bound-op name)
    (dynamic-require generated-rkt name))

  (define manifest (bound-ops))

  (define ((rewired name rearranged) asked)
    (define op (bound-op asked))
    (if (eq? asked name)
        (lambda arguments (apply op (rearranged arguments)))
        op))

  (define ((swapped i j) arguments)
    (list-set (list-set arguments i (list-ref arguments j)) j (list-ref arguments i)))

  (define ((dropped i default) arguments)
    (list-set arguments i default))

  (define (unary name)
    (entry (string->symbol name) name (list (argument 'self 'tensor #f #f #f)) #f 1))

  (define (check-battery ask)
    (define (battery-for name)
      (answered-battery ask (list (find-entry manifest name)) (tables-for name (read-tables))))
    (define (check-caught name . wirings)
      (define b (battery-for name))
      (check-equal? (findings b bound-op) '())
      (for ([op-of (in-list wirings)])
        (check-pred pair? (findings b op-of) (format "~a" name))))
    (define ((wired-to name) _)
      (bound-op name))
    (test-case "a binding with two bools swapped or an argument dropped is caught"
      (check-caught 'topk (rewired 'topk (swapped 3 4)))
      (check-caught 'sum-dim-intlist
                    (rewired 'sum-dim-intlist (dropped 1 #f))
                    (rewired 'sum-dim-intlist (dropped 2 #f))
                    (rewired 'sum-dim-intlist (dropped 3 #f)))
      (check-caught 'batch-norm (rewired 'batch-norm (dropped 6 0.9))))
    (test-case "a binding wired to a neighbour is caught"
      (check-caught 'ge-tensor (wired-to 'gt-tensor))
      (check-caught 'lt-scalar (wired-to 'le-scalar))
      (check-caught 'matmul (wired-to 'mm))
      (check-caught 'masked-fill-scalar (wired-to 'masked-fill-scalar!)))
    (test-case "ops that differ on ties, NaN and large values alone are told apart"
      (define names
        '("relu" "relu6" "all" "any" "median" "nanmedian" "isnan" "isinf" "isposinf" "isneginf"
          "isfinite" "squeeze" "detach"))
      (define known (tables (hasheq) '() (hasheq) (hasheq) (hasheq)))
      (define b (answered-battery ask (map unary names) known))
      (check-equal? (map (lambda (t) (answer-weak (trial-reply t))) (battery-bases b))
                    (map (lambda (_) #f) names))
      (check-regexp-match #rx"^0 ops for which another would pass" (list-ref (summary b) 4)))
    (test-case "every bound op answers as PyTorch does"
      (define b (answered-battery ask manifest (read-tables)))
      (for ([line (in-list (summary b))])
        (printf "[generated-parity-test] ~a\n" line))
      (for ([finding (in-list (findings b bound-op))])
        (with-check-info (['finding finding])
          (fail finding)))))

  (if (python-torch-available?)
      (call-with-oracle check-battery)
      (printf "[generated-parity-test] skipped: python3 `torch` not available ~a\n"
              "(run inside `nix develop`)")))
