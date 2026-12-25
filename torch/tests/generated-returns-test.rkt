#lang racket/base

(module+ test
  (require (only-in racket/match match-define)
           rackunit
           (only-in syntax/macro-testing convert-syntax-error)
           (prefix-in g:
                      (only-in "../generated.rkt"
                               alias cat cumprod! cumsum! detach flip hash-tensor lift-fresh
                               linalg-cholesky-ex linalg-inv-ex linalg-ldl-factor-ex linalg-lu
                               linalg-lu-factor linalg-lu-factor-ex linalg-solve-ex
                               max-unpool3d positive repeat-interleave-self-int
                               repeat-interleave-self-tensor repeat-interleave-tensor
                               requires-grad! reshape slice-inverse slice-tensor sort-tensor
                               sum-dim-intlist topk))
           "../main.rkt"
           (only-in "../foreign/define-generated.rkt" define-generated-op)
           (only-in "../foreign/raw/pressure.rkt" reset-pressure-state!)
           (submod "../foreign.rkt" unsafe))

  (define (cpu-bytes)
    (for/sum ([entry (in-list (native-memory-use))]
              #:when (~> entry car device-type (eq? 'cpu)))
      (cdr entry)))

  (test-case "topk answers values and indices as two values"
    (define-values (values-t indices-t)
      (g:topk (tensor '((1.0 5.0 3.0) (4.0 2.0 6.0))) 2 -1 #t #t))
    (check-equal? (tensor-shape values-t) '(2 2))
    (check-equal? (tensor->list values-t) '(5.0 3.0 6.0 4.0))
    (check-equal? (dtype indices-t) 'int64)
    (check-equal? (tensor->list indices-t) '(1 2 2 0)))

  (test-case "sort-tensor answers the sorted values and their source indices"
    (define-values (values-t indices-t)
      (g:sort-tensor (tensor '(3.0 1.0 2.0)) 0 #t))
    (check-equal? (tensor->list values-t) '(3.0 2.0 1.0))
    (check-equal? (tensor->list indices-t) '(0 2 1)))

  (test-case "gradients flow through the values output"
    (define x (requires-grad! (tensor '(1.0 5.0 3.0))))
    (define-values (top _indices) (g:topk x 2 0 #t #t))
    (backward! (sum top))
    (check-equal? (tensor->list (grad x)) '(0.0 1.0 1.0)))

  (test-case "the ledger accounts every output and releases each on free"
    (define input (randn 64))
    (reclaim-native-memory!)
    (define before (cpu-bytes))
    (define-values (values-t indices-t) (g:topk input 16 0 #t #t))
    (check-equal? (- (cpu-bytes) before) (+ (* 16 4) (* 16 8)))
    (tensor-free! values-t)
    (check-equal? (- (cpu-bytes) before) (* 16 8))
    (tensor-free! indices-t)
    (check-equal? (cpu-bytes) before)
    ;; input outlives the readings, or its finalizer can land between them
    (check-equal? (tensor-shape input) '(64)))

  ;; Only the two outputs are allocated inside the loop, so the trigger can
  ;; only come from the multi-output wrap.
  (test-case "a multi-output call presses on the collector like any other"
    (define mib (* 1024 1024))
    (define (collections)
      (cdr (assq 'pressure-collections (finalizer-diagnostics))))
    (define live-window 12)
    (define call-bytes (* 262144 (+ 4 8)))
    (define source (randn 1048576))
    (for ([_ (in-range 3)]) (reclaim-native-memory!))
    (reset-pressure-state!)
    (define base (cpu-bytes))
    (define before (collections))
    (parameterize ([native-memory-limit (* 32 mib)])
      (define high-water
        (for/fold ([hw 0] [window '()] #:result hw) ([_ (in-range 40)])
          (define-values (top indices) (g:topk source 262144 0 #t #t))
          (values (max hw (- (cpu-bytes) base))
                  (cons (cons top indices)
                        (take window (min (length window) (sub1 live-window)))))))
      (check-true (> (collections) before)
                  "accounting several outputs never reached the trigger")
      (check-true (<= high-water (* (+ live-window 10) call-bytes))
                  (format "ledger reached ~a MiB with ~a MiB live"
                          (quotient high-water mib)
                          (quotient (* (add1 live-window) call-bytes) mib))))
    (check-equal? (tensor-shape source) '(1048576)))

  (test-case "a failing call raises with the op and the ATen message"
    (check-exn #rx"topk.*tr_gen_topk"
               (lambda () (g:topk (tensor '(1.0 2.0 3.0)) 4 0 #t #t))))

  (test-case "an empty int list is a value: no dimensions, not all of them or none given"
    (check-equal? (~> (ones 1) (g:reshape '()) shape) '())
    (check-equal? (~> (tensor '(1 2 3)) (g:flip '()) tensor->list) '(1 2 3))
    (check-equal? (~> (tensor '(1 2 3)) (g:sum-dim-intlist '() #f #f) item) 6)
    (check-equal? (~> (tensor '(1 2 3)) (g:sum-dim-intlist #f #f #f) item) 6))

  (test-case "#f is no int list, and an empty tensor list gets PyTorch's own error"
    (check-exn #rx"length" (lambda () (g:flip (tensor '(1 2 3)) #f)))
    (check-exn #rx"non-empty list of Tensors" (lambda () (g:cat '() 0))))

  (test-case "check_errors raises what the op otherwise answers"
    (define singular (zeros 2 2))
    (define factorings
      (hasheq 'cholesky (lambda (check?) (g:linalg-cholesky-ex singular #f check?))
              'inv (lambda (check?) (g:linalg-inv-ex singular check?))
              'ldl (lambda (check?) (g:linalg-ldl-factor-ex singular #f check?))
              'lu (lambda (check?) (g:linalg-lu-factor-ex singular #t check?))
              'solve (lambda (check?) (g:linalg-solve-ex singular (ones 2 2) #t check?))))
    (for ([(name factor) (in-hash factorings)])
      (with-check-info (['name name])
        (check-not-exn (lambda () (factor #f)))
        (check-exn #rx"singular|positive-definite|is zero|error code" (lambda () (factor #t))))))

  (test-case "requires-grad! sets the flag it is given"
    (define x (ones 2))
    (for ([on? (in-list '(#t #f))])
      (check-equal? (requires-grad? (g:requires-grad! x on?)) on?)))

  (test-case "detach alone of the identities drops the gradient"
    (define x (requires-grad! (ones 2)))
    (for ([(op keeps?) (in-hash (hasheq g:alias #t g:lift-fresh #t g:positive #t g:detach #f))])
      (check-equal? (requires-grad? (op x)) keeps? (format "~a" op))))

  (test-case "an argument PyTorch only checks reaches it: a wrong one is refused"
    (define counts (tensor '(1 2)))
    (define volume (ones 1 1 2 2 2))
    (define matrix (tensor '((2.0 1.0) (1.0 3.0))))
    (define places (zeros 1 1 2 2 2 #:dtype 'int64))
    (define rows
      (list (list (lambda (size) (g:repeat-interleave-tensor counts size)) 3 4)
            (list (lambda (size) (g:repeat-interleave-self-int counts 3 #f size)) 6 5)
            (list (lambda (size) (g:repeat-interleave-self-tensor counts counts #f size)) 3 4)
            (list (lambda (dtype) (g:cumsum! (ones 2) 0 dtype)) 'float32 'float64)
            (list (lambda (dtype) (g:cumprod! (ones 2) 0 dtype)) 'float32 'float64)
            (list (lambda (mode) (g:hash-tensor counts '() #f mode)) 0 1)
            (list (lambda (pivot?) (g:linalg-lu matrix pivot?)) #t #f)
            (list (lambda (pivot?) (g:linalg-lu-factor matrix pivot?)) #t #f)
            (list (lambda (pivot?) (g:linalg-lu-factor-ex matrix pivot? #f)) #t #f)
            (list (lambda (stride) (g:max-unpool3d volume places '(4 4 4) stride '(0 0 0)))
                  '(2 2 2)
                  '(0 0 0))))
    (for ([row (in-list rows)] [i (in-naturals)])
      (match-define (list op right wrong) row)
      (check-not-exn (lambda () (op right)) (format "row ~a" i))
      (check-exn exn:fail? (lambda () (op wrong)) (format "row ~a" i))))

  (test-case "slice-inverse answers the tensor a slice came from"
    (define whole (tensor '((1 2 3 4) (5 6 7 8) (9 10 11 12))))
    (for ([slicing (in-list '((0 1 3 1) (1 1 4 2) (1 #f 3 1)))])
      (define part (apply g:slice-tensor whole slicing))
      (check-equal? (tensor->list (apply g:slice-inverse part whole slicing))
                    (tensor->list whole))))

  (test-case "#:returns below 2 is a syntax error"
    (check-exn
     #rx"a single return takes no #:returns clause"
     (lambda ()
       (convert-syntax-error
        (let ()
          (define-generated-op one tr_gen_topk #:returns 1 ([self tensor]))
          (void))))))

  (test-case "#:returns-list names one of the op's arguments"
    (check-exn
     #rx"the aligned list is one of the arguments"
     (lambda ()
       (convert-syntax-error
        (let ()
          (define-generated-op norms tr_gen__foreach_norm_scalar #:returns-list other
            ([self tensor-list] [ord scalar] [dtype optional-dtype]))
          (void))))))

  (test-case "#:inplace takes a receiver"
    (check-exn
     #rx"an in-place op takes its receiver first"
     (lambda ()
       (convert-syntax-error
        (let ()
          (define-generated-op nothing! tr_gen__foreach_sqrt_ #:inplace ())
          (void))))))

  (test-case "an unknown argument kind names the op"
    (check-exn
     #rx"unknown argument kind for mystery-op: tensr"
     (lambda ()
       (convert-syntax-error
        (let ()
          (define-generated-op mystery-op tr_gen_topk ([self tensr]))
          (void)))))))
