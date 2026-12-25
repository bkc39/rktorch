#lang racket/base

(module+ test
  (require (only-in racket/list check-duplicates list-set)
           (only-in racket/match match* match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt"
                    + backward! grad ones requires-grad! sum tensor tensor->list zeros ~>)
           (only-in "private/parity-battery.rkt"
                    answered-battery battery-bases battery-edges trial-accepted? trial-label
                    trial-reply)
           (only-in "private/parity-derive.rkt" scalar-kind?)
           (only-in "private/parity-manifest.rkt"
                    argument entry entry-arguments entry-name find-entry)
           (only-in "private/parity-oracle.rkt" answer-weak call-with-oracle)
           (only-in "private/parity-report.rkt" findings summary)
           (only-in "private/parity-tables.rkt" bound-ops read-tables tables tables-for)
           (only-in "private/python-env.rkt" python-check python-torch-available? tol))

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
    (entry (string->symbol name) name (list (argument 'self 'tensor #f #f #f)) #f 1 #f))

  (define (gradient op arguments)
    (define x (requires-grad! (ones 3 2)))
    (define (->argument a)
      (if (pair? a) (tensor a #:dtype 'int64) a))
    (~> (apply (bound-op op) x (map ->argument arguments)) sum backward!)
    (grad x))

  (define (check-gradients)
    (test-case "an argument that changes the gradient alone changes it as PyTorch's does"
      (define cases (python-check "gradient_parity.py"))
      (check-false (check-duplicates cases #:key (lambda (c) (hash-remove c 'arguments))))
      (for ([c (in-list cases)])
        (match-define
          (hash-table ('op op) ('arguments arguments) ('sparse sparse?) ('values values))
          c)
        (define g (gradient (string->symbol op) arguments))
        (define label (format "~a ~a" op arguments))
        (check-within (tensor->list (+ (zeros 3 2) g)) values tol label)
        (if sparse?
            (check-exn exn:fail? (lambda () (tensor->list g)) label)
            (check-not-exn (lambda () (tensor->list g)) label)))))

  (define (takes-exact-scalars-on-integers? b)
    (for/or ([t (in-list (battery-edges b))])
      (and (equal? "[exact scalars]" (trial-label t)) (trial-accepted? t))))

  (define ((scalars-as-doubles e) asked)
    (define op (bound-op asked))
    (define (->double arg v)
      (match* ((scalar-kind? arg) v)
        [(#f _) v]
        [(_ (? list? vs)) (map real->double-flonum vs)]
        [(_ (? exact-integer? n)) (real->double-flonum n)]
        [(_ _) v]))
    (lambda arguments (apply op (map ->double (entry-arguments e) arguments))))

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
    (test-case "a binding that passes every Scalar as a double is caught"
      (define-values (caught not-caught)
        (for*/fold ([caught '()] [not-caught '()])
                   ([e (in-list manifest)]
                    #:when (ormap scalar-kind? (entry-arguments e))
                    [b (in-value (battery-for (entry-name e)))]
                    #:when (takes-exact-scalars-on-integers? b))
          (define name (entry-name e))
          (check-equal? (findings b bound-op) '())
          (if (pair? (findings b (scalars-as-doubles e)))
              (values (cons name caught) not-caught)
              (values caught (cons name not-caught)))))
      ;; True division answers in floating point, where 2 and 2.0 divide alike.
      (check-equal? not-caught '(div-scalar))
      (check-true (> (length caught) 20) (format "~a" caught)))
    (test-case "ops that differ on ties, NaN and large values alone are told apart"
      (define names
        '("relu" "relu6" "all" "any" "median" "nanmedian" "isnan" "isinf" "isposinf" "isneginf"
          "isfinite" "squeeze" "detach"))
      (define known (tables (hasheq) '() (hasheq) (hasheq) (hasheq)))
      (define b (answered-battery ask (map unary names) known))
      (check-equal? (map (lambda (t) (answer-weak (trial-reply t))) (battery-bases b))
                    (map (lambda (_) #f) names))
      (check-not-false (member "0 ops for which another would pass, unrecorded" (summary b))))
    (test-case "every bound op answers as PyTorch does"
      (define b (answered-battery ask manifest (read-tables)))
      (for ([line (in-list (summary b))])
        (printf "[generated-parity-test] ~a\n" line))
      (for ([finding (in-list (findings b bound-op))])
        (with-check-info (['finding finding])
          (fail finding)))))

  (cond
    [(python-torch-available?)
     (call-with-oracle check-battery)
     (check-gradients)]
    [else
     (printf "[generated-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside `nix develop`)")]))
