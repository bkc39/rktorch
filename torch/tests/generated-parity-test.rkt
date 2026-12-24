#lang racket/base

;; Run: raco test torch/tests/generated-parity-test.rkt (inside `nix develop`,
;; which provides Python torch; the battery SKIPS when python3 can't import it).

(module+ test
  (require (only-in racket/list first)
           (only-in racket/match match-define)
           (only-in racket/port open-output-nowhere)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           (only-in "../main.rkt" randn)
           (only-in "private/parity-battery.rkt" battery findings pose summary trial)
           (only-in "private/parity-derive.rkt" alternates candidates)
           (only-in "private/parity-manifest.rkt" argument-kind entry entry-arguments entry-name)
           (only-in "private/parity-oracle.rkt" answer ask group question refusal)
           (only-in "private/parity-tables.rkt" bound-ops known recorded)
           (only-in "private/python-env.rkt" python python-torch-available?))

  (define-runtime-path generated-rkt "../generated.rkt")
  (define-runtime-path crashing-oracle "python/parity_crash.py")

  (define (bound-op name)
    (dynamic-require generated-rkt name))

  (define manifest (bound-ops))
  (define tables (recorded))
  (define nothing-known (known (hasheq) '() (hasheq)))

  (define (bound-entry name)
    (findf (lambda (e) (eq? name (entry-name e))) manifest))

  (define (accepted-with results specs)
    (answer specs results #f #t))

  (define (result dtype shape . values)
    (hasheq 'dtype dtype 'shape shape 'values values))

  (define (checked name reply #:op-of [op-of bound-op] #:known [tables nothing-known])
    (findings (battery tables (list (trial (bound-entry name) "" reply)) '() '()) op-of))

  (test-case "every bound op derives argument lists of its own arity"
    (for ([e (in-list manifest)])
      (define arity (length (entry-arguments e)))
      (for ([specs (in-list (candidates e))])
        (check-equal? (length specs) arity (format "~a" (entry-name e))))))

  (test-case "an alternate changes the one argument it is for"
    (for* ([e (in-list manifest)]
           [base (in-value (first (candidates e)))]
           [position (in-range (length base))]
           [specs (in-list (alternates e base position))])
      (check-equal? (for/list ([a (in-list base)] [b (in-list specs)] [i (in-naturals)]
                               #:unless (equal? a b))
                      i)
                    (list position)
                    (format "~a ~a" (entry-name e) specs))))

  (test-case "a result agrees by dtype, shape and value"
    (define (floor-of specs . expected)
      (checked 'floor-tensor (accepted-with (list (apply result expected)) (list specs))))
    (check-equal? (floor-of '(float32 (1.5 -0.5)) "float32" '(2) 1.0 -1.0) '())
    (check-equal? (floor-of '(float32 (+nan.0 +inf.0)) "float32" '(2) "+nan.0" "+inf.0") '())
    (check-equal? (floor-of '(float32 (+nan.0)) "float32" '(1) 0.0)
                  '("floor-tensor: result 0: element 0 is +nan.0, not 0.0"))
    (check-equal? (floor-of '(float32 (1.5)) "float32" '(1) "+nan.0")
                  '("floor-tensor: result 0: element 0 is 1.0, not +nan.0"))
    (check-equal? (floor-of '(float32 (1.5)) "float32" '(1 1) 1.0)
                  '("floor-tensor: result 0: shape (1), not (1 1)"))
    (check-equal? (floor-of '(float32 (1.5)) "float64" '(1) 1.0)
                  '("floor-tensor: result 0: dtype float32, not float64")))

  (test-case "bool, int64 and int32 results are read in their own dtype"
    (define (agrees name specs . expected)
      (check-equal? (checked name (accepted-with (list (apply result expected)) specs)) '()))
    (agrees 'gt-scalar '((float32 (1.0 3.0)) 2.0) "bool" '(2) 0 1)
    (agrees 'argsort '((float32 (3.0 1.0 2.0)) 0 #f) "int64" '(3) 1 2 0)
    (agrees 'sum-dim-intlist '((float32 (3.0 1.0)) #f #f int32) "int32" '() 4))

  (test-case "a dtype with no reader is a finding"
    (check-equal? (checked 'sum-dim-intlist
                           (accepted-with (list (result "complex32" '() '(4.0 0.0)))
                                          '((float32 (3.0 1.0)) #f #f int32)))
                  '("sum-dim-intlist: generated-parity: no reader for the elements of a complex32 tensor")))

  (test-case "the shim refuses an empty int array, so a derived one has elements"
    (check-exn #rx"null argument"
               (lambda ()
                 ((bound-op 'max-pool2d) (randn 1 1 4 4) '(2 2) '() '(0 0) '(1 1) #f)))
    (for ([e (in-list manifest)])
      (for ([arg (in-list (entry-arguments e))]
            [spec (in-list (first (candidates e)))]
            #:when (eq? 'int-array (argument-kind arg)))
        (check-false (null? spec) (format "~a" (entry-name e))))))

  (test-case "a rejected op is a finding unless it is listed, a listed one if it runs"
    (define listed (known (hasheq) '() (hasheq 'floor-tensor "a reason")))
    (define agreeing (accepted-with (list (result "float32" '(1) 1.0)) '((float32 (1.5)))))
    (define rejecting (refusal "RuntimeError: boom"))
    (check-equal? (checked 'floor-tensor rejecting)
                  '("floor-tensor: PyTorch rejects it: RuntimeError: boom"))
    (check-equal? (checked 'floor-tensor rejecting #:known listed) '())
    (check-equal? (checked 'floor-tensor agreeing #:known listed)
                  '("floor-tensor: listed as untested, but it runs and agrees; delete its line")))

  (test-case "a recipe for no op of the manifest is a finding"
    (define stale (known (hasheq 'gone '()) '() (hasheq)))
    (check-equal? (findings (battery stale '() '() '()) bound-op)
                  '("gone: a recipe or untested line names no op of the manifest")))

  (define crashes '("dies" "damaged" "stalls" "fine"))

  (define (crash-replies)
    (parameterize ([current-error-port (open-output-nowhere)])
      (ask (for/list ([op (in-list (cons "fine" crashes))])
             (question (entry 'op op '() #f 1) (list (group #f '(())))))
           #:script crashing-oracle)))

  (if python
      (test-case "an op that kills Python is named and the others are still answered"
        (define fine (answer '() '() #f #f))
        (match-define (list before (refusal death) damaged (refusal stall) after) (crash-replies))
        (check-regexp-match #rx"^kills the Python process" death)
        (check-equal? stall "runs out of time")
        (check-equal? (list before damaged after) (list fine fine fine)))
      (printf "[generated-parity-test] skipped the crash case: no python3\n"))

  (define (swapping name i j)
    (lambda (asked)
      (define op (bound-op asked))
      (if (eq? asked name)
          (lambda arguments
            (apply op
                   (for/list ([a (in-list arguments)] [position (in-naturals)])
                     (cond
                       [(= position i) (list-ref arguments j)]
                       [(= position j) (list-ref arguments i)]
                       [else a]))))
          op)))

  (define (stuck name i value)
    (lambda (asked)
      (define op (bound-op asked))
      (if (eq? asked name)
          (lambda arguments
            (apply op
                   (for/list ([a (in-list arguments)] [position (in-naturals)])
                     (if (= position i) value a))))
          op)))

  (define (posed-for name)
    (pose ask (list (bound-entry name)) nothing-known))

  (cond
    [(not (python-torch-available?))
     (printf "[generated-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside `nix develop`)")]
    [else
     (test-case "a binding with two bools swapped or an argument dropped is caught"
       (define topk (posed-for 'topk))
       (check-equal? (findings topk bound-op) '())
       (check-pred pair? (findings topk (swapping 'topk 3 4)))
       (define sums (posed-for 'sum-dim-intlist))
       (check-equal? (findings sums bound-op) '())
       (check-pred pair? (findings sums (stuck 'sum-dim-intlist 1 #f)))
       (check-pred pair? (findings sums (stuck 'sum-dim-intlist 2 #f)))
       (check-pred pair? (findings sums (stuck 'sum-dim-intlist 3 #f))))
     (test-case "every bound op answers as PyTorch does"
       (define posed (pose ask manifest tables))
       (for ([line (in-list (summary posed))])
         (printf "[generated-parity-test] ~a\n" line))
       (for ([finding (in-list (findings posed bound-op))])
         (with-check-info (['finding finding])
           (fail finding))))]))
