#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in "../generated.rkt" unbind-int)
           "../main.rkt"
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/nothing-stays.rkt" check-nothing-stays)
           (only-in "private/op-calls.rkt" crossings-of)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/race-harness.rkt" with-race-hook)
           (only-in "private/tally-devices.rkt" spin-until)
           (only-in "private/tensor-contents.rkt" first-value)
           (only-in "private/within.rkt" bounded-test))

  (define (leaf)
    (tensor '((1.0 2.0) (3.0 4.0)) #:requires-grad? #t))

  (define (changed-in-place t change! by)
    (change! t by)
    t)

  (define (view-of-changed t)
    (define flat (view t -1))
    (mul! t 2)
    flat)

  (define (write-diagonal! t v)
    (ref! t (tensor '((#t #f) (#f #t))) v))

  (define places (tensor '((0 1) (1 0))))


  (define (row-of-three t)
    (~> t (reshape -1) (narrow 0 0 3)))

  (define (image t)
    (reshape t 1 1 2 2))

  (define (left-singular t)
    (define-values (u _s _vh) (linalg-svd t))
    u)

  (define (cases)
    (define x (leaf))
    (hasheq 'leaf x
            'untracked (detach x)
            'of-untracked (* (detach x) 2)
            'no-grad (with-no-grad (* x x))
            'detached (detach (* x x))
            'add (+ x x)
            'add-number (+ x 1)
            'mul (* x x)
            'mean (mean x)
            'matmul (@ x x)
            'matmul-vector (@ x (ones 2))
            'view (view x -1)
            'transpose (transpose x 0 1)
            'sum (sum x)
            'sum-dim (sum x 1)
            'mean-dim (mean x '(0 1))
            'max-dim ((first-value max) x 1)
            'prod-dim (prod x 0)
            'std (std x)
            'amax (amax x 1)
            'norm (norm x)
            'round-decimals (round x #:decimals 1)
            'in-place (changed-in-place (* x x) sub! (detach x))
            'in-place-number (changed-in-place (* x x) mul! 3)
            'view-of-changed (view-of-changed (* x 1))
            'to-float64 (to x 'float64)
            'diag-of-vector (diag (ref x 0))
            'diag-of-matrix (diag x)
            'scatter (scatter x 1 places x)
            'scatter-number (scatter x 1 places 2)
            'repeat-interleave (repeat-interleave x 2)
            'repeat-interleave-dim (repeat-interleave x 2 0)
            'repeat-interleave-counts (repeat-interleave x (tensor '(1 2)) 0)
            'split (car (split x 1))
            'split-sizes (car (split x '(1 1)))
            'split-with-sizes (car (split-with-sizes x '(1 1)))
            'chunk (car (chunk x 2))
            'unbind (car (unbind x))
            'repeat (repeat x 2 1)
            'expand (expand x 3 2 2)
            'meshgrid (car (meshgrid (ref x 0) (ref x 1)))
            'clone (clone x)
            'unique (unique x)
            'ref-all (ref x)
            'ref-pair (ref x '(0 1) '(1 0))
            'ref-vector (ref x '(1 0))
            'ref-matrix (ref x places)
            'ref-mask (ref x (> x 2))
            'ref!-pair (changed-in-place (* x 1) (lambda (t v) (ref! t '(0 1) '(1 0) v)) 9)
            'ref!-vector (changed-in-place (* x 1) (lambda (t v) (ref! t '(1) v)) 9)
            'ref!-mask (changed-in-place (* x 1) write-diagonal! 9)
            'ref!-mask-one (changed-in-place (* x 1) write-diagonal! (tensor 9))
            'ref!-mask-each (changed-in-place (* x 1) write-diagonal! (tensor '(9.0 8.0)))
            'to-float64 (to x 'float64)
            'bmm (bmm (unsqueeze x 0) (unsqueeze x 0))
            'outer (outer (ref x 0) (ref x 1))
            'linalg-cross (linalg-cross (row-of-three x) (row-of-three x))
            'linalg-det (linalg-det x)
            'linalg-inv (linalg-inv x)
            'linalg-solve (linalg-solve x (ref x 0))
            'linalg-svd (left-singular x)
            'einsum (einsum "ij->ji" x)
            'elu (elu x)
            'softplus (softplus x)
            'cosine-similarity (cosine-similarity x x)
            'pixel-shuffle (pixel-shuffle (reshape x 4 1 1) 2)
            'avg-pool1d (avg-pool1d x 2)
            'pad (pad x '(1 1))
            'pad-reflect (pad x '(1 1) #:mode 'reflect)
            'pad-replicate (pad x '(1 1) #:mode 'replicate)
            'pad-circular (pad x '(1 1) #:mode 'circular)
            'interpolate (interpolate (image x) #:size 3)
            'interpolate-area (interpolate (image x) #:size 1 #:mode 'area)
            'interpolate-bicubic (interpolate (image x) #:size 3 #:mode 'bicubic)
            'interpolate-antialias (interpolate (image x) #:size 3 #:mode 'bilinear
                                                #:antialias? #t)
            'unsqueeze-in-place (changed-in-place (* x x) unsqueeze! 0)))

  (define names
    (for/hasheq ([(key t) (in-hash (cases))])
      (values key (grad-fn t))))

  (test-case "N1: a tensor no operation made has no grad-fn"
    (check-false (hash-ref names 'leaf))
    (check-false (hash-ref names 'untracked))
    (check-false (grad-fn (requires-grad! (ones 2)))))

  (test-case "N2: a result names the operation that made it"
    (check-equal? (hash-ref names 'add) "AddBackward0")
    (check-equal? (hash-ref names 'mul) "MulBackward0")
    (check-equal? (hash-ref names 'mean) "MeanBackward0")
    (check-equal? (hash-ref names 'sum-dim) "SumBackward1")
    (check-equal? (hash-ref names 'norm) "LinalgVectorNormBackward0")
    (check-equal? (hash-ref names 'outer) "MulBackward0")
    (check-equal? (hash-ref names 'linalg-solve) "LinalgSolveExBackward0")
    (check-equal? (hash-ref names 'einsum) "PermuteBackward0")
    (check-equal? (hash-ref names 'pad) "ConstantPadNdBackward0")
    (check-equal? (hash-ref names 'interpolate) "UpsampleNearest2DBackward0")
    (check-equal? (hash-ref names 'norm) "LinalgVectorNormBackward0")
    (for ([key (in-list '(ref!-pair ref!-vector ref!-mask ref!-mask-one ref!-mask-each))])
      (check-equal? (hash-ref names key) "IndexPutBackward0" (symbol->string key))))

  (test-case "N3: a result with no gradient recorded has no grad-fn"
    (for ([key (in-list '(of-untracked no-grad detached))])
      (check-false (hash-ref names key) (symbol->string key))))

  (cond
    [(not (python-torch-available?))
     (printf "[grad-fn-test] N2 against PyTorch skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "N1, N2, N3: the name is PyTorch's"
       (define expected
         (for/hasheq ([(key name) (in-hash (python-check "grad_fn.py"))])
           (values key (and (string? name) name))))
       (define renamed
         (hasheq 'add-number '("AddBackward1" "AddBackward0")
                 'in-place-number '("MulBackward1" "MulBackward0")
                 'ref-vector '("IndexSelectBackward0" "IndexBackward0")))
       (check-equal? (sort (hash-keys names) symbol<?) (sort (hash-keys expected) symbol<?))
       (for ([(key name) (in-hash names)])
         (define theirs (hash-ref expected key))
         (check-equal? (list name theirs)
                       (hash-ref renamed key (list theirs theirs))
                       (symbol->string key))))])

  (test-case "a grad-fn PyTorch cannot rebuild is its error, and the next call works"
    (define x (leaf))
    (define y (* x 2.0))
    (match-define (list part _) (unbind-int y 0))
    (mul! y 2)
    (check-exn #rx"^grad-fn: .*Output 0 of Unbind" (lambda () (grad-fn part)))
    (check-equal? (grad-fn (* x x)) "MulBackward0"))

  (test-case "only a tensor has a grad-fn"
    (check-exn (refused-by? "grad-fn-test" "grad-fn") (lambda () (grad-fn 1))))

  (test-case "N4: reading a grad-fn is one crossing and registers no handle"
    (define y (* (leaf) 2))
    (define registered 0)
    (with-race-hook (lambda (name _subject)
                      (when (eq? name 'handle-registered)
                        (set! registered (add1 registered))))
      (check-equal? (grad-fn y) "MulBackward1"))
    (check-equal? registered 0)
    (check-equal? (crossings-of (lambda () (grad-fn y))) 1))

  (bounded-test "N4: reading a grad-fn keeps neither the graph nor its tensors"
    (define y (* (leaf) 2))
    (check-nothing-stays 10000 65536 (lambda () (grad-fn y)))
    (check-nothing-stays 2000 65536
                         (lambda ()
                           (define x (ones 64 #:requires-grad? #t))
                           (grad-fn (* (* x x) x))))
    (check-equal? (grad-fn y) "MulBackward1"))

  (bounded-test "another thread's grad-fn does not write over a name being read"
    (define product (* (leaf) 2))
    (define total (sum (leaf)))
    (define here (current-thread))
    (define go (box #f))
    (define other (box #f))
    (define w
      (thread (lambda ()
                (let wait ()
                  (unless (unbox go)
                    (sleep 0)
                    (wait)))
                (set-box! other (grad-fn total)))))
    (sleep 0)
    (define mine
      (with-race-hook (lambda (name _subject)
                        (when (and (eq? name 'grad-fn-lent) (eq? (current-thread) here))
                          (set-box! go #t)
                          (spin-until (lambda () (unbox other)) #:seconds 0.2)))
        (grad-fn product)))
    (sync w)
    (check-equal? (list mine (unbox other)) '("MulBackward1" "SumBackward0"))))
