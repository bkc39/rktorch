#lang racket/base

(module+ test
  (require (only-in racket/list check-duplicates first list-set)
           (only-in racket/match match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt"
                    + backward! grad ones requires-grad! set-num-threads! sum tensor tensor->list
                    zeros ~>)
           (only-in "private/parity-battery.rkt"
                    answered-battery battery-bases battery-edges trial-accepted? trial-label
                    trial-reply)
           (only-in "private/parity-derive.rkt" scalar-kind?)
           (only-in "private/parity-manifest.rkt"
                    argument entry entry-arguments entry-name entry-no-retry? find-entry)
           (only-in "private/parity-oracle.rkt"
                    answer-run answer-weak call-with-oracle group input-question refusal-undefined?
                    run-results)
           (only-in "private/parity-report.rkt" aliases findings summary)
           (only-in "private/parity-tables.rkt"
                    bound-ops read-tables tables-for tables-untested tables-with)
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
    (define answers
      (call-with-values (lambda () (apply (bound-op op) x (map ->argument arguments))) list))
    (~> answers first sum backward!)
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

  (define (in-floating-point? described)
    (member (hash-ref described 'dtype) '("float32" "float64")))

  (define (answers-exact-scalars-exactly? b)
    (for/or ([t (in-list (battery-edges b))])
      (and (equal? "[exact scalars]" (trial-label t))
           (trial-accepted? t)
           (~> t trial-reply answer-run run-results (ormap in-floating-point? _) not))))

  (define ((scalars-as-doubles e) asked)
    (define op (bound-op asked))
    (define (->double arg v)
      (if (scalar-kind? arg)
          (match v
            [(? list? vs) (map real->double-flonum vs)]
            [(? exact-integer? n) (real->double-flonum n)]
            [_ v])
          v))
    (lambda arguments (apply op (map ->double (entry-arguments e) arguments))))

  (define (check-battery ask)
    (define all-tables (read-tables))
    (define (battery-of entries)
      (answered-battery ask entries (tables-for (map entry-name entries) all-tables)))
    (define (battery-for . names)
      (battery-of (map (lambda (name) (find-entry manifest name)) names)))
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
      (check-caught 'batch-norm (rewired 'batch-norm (dropped 6 0.9)))
      (check-caught 'conv3d (rewired 'conv3d (dropped 6 1)))
      (check-caught 'col2im (rewired 'col2im (dropped 4 '(0 0)))))
    (test-case "a binding wired to a neighbour is caught"
      (check-caught 'ge-tensor (wired-to 'gt-tensor))
      (check-caught 'lt-scalar (wired-to 'le-scalar))
      (check-caught 'matmul (wired-to 'mm))
      (check-caught 'masked-fill-scalar (wired-to 'masked-fill-scalar!)))
    (test-case "a binding only a hand-written input tells apart is caught"
      (define (mutant name change)
        (match change
          [`(swaps ,i ,j) (rewired name (swapped i j))]
          [`(fixes ,i ,v) (rewired name (dropped i v))]
          [`(calls ,other) (wired-to other)]))
      (define changes
        '((add-scalar (swaps 1 2))
          (add-scalar! (swaps 1 2))
          (sub-scalar (swaps 1 2))
          (sub-scalar! (swaps 1 2))
          (subtract-scalar (swaps 1 2))
          (subtract-scalar! (swaps 1 2))
          (gru-input (swaps 7 8))
          (lstm-input (swaps 7 8))
          (rnn-relu-input (swaps 7 8))
          (rnn-tanh-input (swaps 7 8))
          (linalg-vecdot (swaps 0 1))
          (movedim-intlist (swaps 1 2))
          (moveaxis-intlist (swaps 1 2))
          (linalg-ldl-factor-ex (swaps 1 2) (fixes 1 #f) (fixes 1 #t))
          (linalg-ldl-factor (fixes 1 #f) (fixes 1 #t))
          (linalg-ldl-solve (fixes 3 #f) (fixes 3 #t))
          (argsort-stable (fixes 1 #f) (fixes 1 #t))
          (isin-tensor-tensor (fixes 2 #f) (fixes 2 #t))
          (cdist (fixes 3 #f) (fixes 3 1) (fixes 3 2))
          (alias (calls atleast-1d) (calls atleast-2d) (calls conj) (calls conj-physical)
                 (calls dequantize-self) (calls lift) (calls positive) (calls real)
                 (calls resolve-conj) (calls resolve-neg))
          (lift (calls alias) (calls resolve-conj))
          (resolve-neg (calls alias))
          (atleast-1d (calls alias) (calls atleast-2d))
          (atleast-2d (calls alias) (calls atleast-1d))
          (dequantize-self (calls alias))
          (t (calls adjoint))
          (detach! (calls conj-physical!))
          (dot (calls vdot))
          (vdot (calls dot) (calls inner) (calls matmul))
          (sgn (calls sign))
          (sgn! (calls sign!))
          (i0 (calls special-modified-bessel-i0))
          (chain-matmul (calls linalg-multi-dot))))
      (for ([line (in-list changes)])
        (match-define (cons name wirings) line)
        (apply check-caught name (map (lambda (change) (mutant name change)) wirings))))
    (test-case "two names of one function are aliases, and neighbours never are"
      (define (aliases-among names)
        (aliases (apply battery-for names)))
      (for ([names (in-list '((acos-tensor arccos) (ge-tensor greater-equal-tensor)))])
        (check-equal? (aliases-among names) (list names)))
      (for ([names (in-list '((ge-tensor gt-tensor) (ge-scalar gt-scalar) (le-tensor lt-tensor)
                              (le-scalar lt-scalar) (matmul mm) (fmod-tensor remainder-tensor)
                              (fmod-scalar remainder-scalar) (column-stack hstack)
                              (grid-sampler grid-sampler-2d) (nll-loss nll-loss-nd)))])
        (check-equal? (aliases-among names) '())))
    (test-case "an answer read from memory the arguments don't determine is refused"
      (define (answer-to name . specs)
        (define question (input-question (find-entry manifest name) (list (group #f specs)) #f))
        (match-define (list reply) (ask (list question)))
        reply)
      (for ([undefined
             (in-list
              '((embedding-bag
                 (randn 4 3) (int64 (0 1 2)) (int64 (0 1 0)) #f 0 #f #f #f)
                (slow-conv-transpose2d
                 (randn 4 4 5 6) (randn 4 4 2 2) (3 2) #f (1 1) (0 0) (0 0) (1 1))
                (slow-conv3d
                 (randn 4 4 4 5 6) (randn 4 4 2 2 2) (3 2 2) #f (1 1 1) (0 0 0))))])
        (match-define (cons name specs) undefined)
        (check-pred refusal-undefined? (answer-to name specs) (format "~a" name))))
    (test-case "an op that draws or writes and lacks #:no-retry is caught"
      (for ([e (in-list manifest)]
            #:when (entry-no-retry? e)
            #:unless (hash-has-key? (tables-untested all-tables) (entry-name e)))
        (define b (battery-of (list (struct-copy entry e [no-retry? #f]))))
        (check-match (findings b bound-op) (list (regexp #rx"lacks #:no-retry")))))
    (test-case "a binding that passes every Scalar as a double is caught"
      (define-values (caught not-caught)
        (for*/fold ([caught '()] [not-caught '()])
                   ([e (in-list manifest)]
                    #:when (ormap scalar-kind? (entry-arguments e))
                    [b (in-value (battery-for (entry-name e)))]
                    #:when (answers-exact-scalars-exactly? b))
          (define name (entry-name e))
          (check-equal? (findings b bound-op) '())
          (if (pair? (findings b (scalars-as-doubles e)))
              (values (cons name caught) not-caught)
              (values caught (cons name not-caught)))))
      (check-equal? not-caught '())
      (check-true (> (length caught) 20) (format "~a" caught)))
    (test-case "ops that differ on ties, NaN and large values alone are told apart"
      (define names
        '("relu" "relu6" "all" "any" "median" "nanmedian" "isnan" "isinf" "isposinf" "isneginf"
          "isfinite" "squeeze" "detach"))
      (define b (answered-battery ask (map unary names) (tables-with)))
      (check-equal? (map (lambda (t) (answer-weak (trial-reply t))) (battery-bases b))
                    (map (lambda (_) #f) names))
      (check-not-false (member "0 ops for which another would pass, unrecorded" (summary b))))
    (test-case "every bound op answers as PyTorch does"
      (define b (answered-battery ask manifest all-tables))
      (for ([line (in-list (summary b))])
        (printf "[generated-parity-test] ~a\n" line))
      (for ([finding (in-list (findings b bound-op))])
        (with-check-info (['finding finding])
          (fail finding)))))

  (cond
    [(python-torch-available?)
     ;; libtorch's max-unpool2d races where two inputs share an output cell
     (set-num-threads! 1)
     (call-with-oracle check-battery)
     (check-gradients)]
    [else
     (printf "[generated-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside `nix develop`)")]))
