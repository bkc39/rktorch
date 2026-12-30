#lang racket/base

(module+ test
  (require (only-in racket/match match)
           (only-in rackunit check-equal? check-exn test-case with-check-info)
           (only-in "../foreign/addresses.rkt" tensor-storage-ptr)
           "../main.rkt"
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/tensor-contents.rkt" integers)
           (only-in "private/twin-tensors.rkt" check-twin twin-tensor))

  (define (blamed-here op)
    (refused-by? "indexing-parity-test" (regexp-quote op)))

  (define (check-outcome want refused? thunk)
    (match want
      ["refused" (check-exn refused? thunk)]
      [(list result) (check-twin (thunk) result)]))

  (define (spec j)
    (match j
      ["..." '...]
      ['null #f]
      [(hash-table ('slice (list start end step)))
       (:: (and (exact-integer? start) start) (and (exact-integer? end) end) step)]
      [(? hash?) (twin-tensor j)]
      [_ j]))

  (define (cube)
    (integers 2 3 4))

  (define (as-tensor v)
    (if (tensor? v) v (tensor v)))

  (define (check-indexed row)
    (define specs (map spec (hash-ref row 'specs)))
    (define t (cube))
    (define (picked) (as-tensor (apply tensor-ref t specs)))
    (define read (hash-ref row 'read))
    (check-outcome read exn:fail? picked)
    (unless (equal? read "refused")
      (define got (picked))
      (unless (null? (shape got))
        (check-equal? (and (positive? (numel got))
                           (= (tensor-storage-ptr t) (tensor-storage-ptr got)))
                      (hash-ref row 'shared))))
    (for ([write (in-list (hash-ref row 'writes))])
      (define value (match (hash-ref write 'value) [(? hash? j) (twin-tensor j)] [n n]))
      (with-check-info (['value (hash-ref write 'value)])
        (check-outcome (hash-ref write 'result)
                       exn:fail?
                       (lambda ()
                         (define target (cube))
                         (apply tensor-ref! target value specs)
                         target)))))

  (define m (tensor '((0.0 1.0 2.0) (3.0 4.0 5.0))))
  (define all-ones (ones 2 3))

  (define (changed write!)
    (define t (clone m))
    (write! t)
    t)

  (define ops
    (hash "gather" (lambda (i) (gather m 1 i))
          "index-add!" (lambda (i) (changed (lambda (t) (index-add! t 0 i all-ones))))
          "index-copy!" (lambda (i) (changed (lambda (t) (index-copy! t 0 i all-ones))))
          "index-fill!" (lambda (i) (changed (lambda (t) (index-fill! t 0 i 9))))
          "index-select" (lambda (i) (index-select m 0 i))
          "one-hot" (lambda (i) (one-hot i 2))
          "repeat-interleave" (lambda (i) (repeat-interleave m i 0))
          "scatter" (lambda (i) (scatter m 1 i all-ones))
          "scatter!" (lambda (i) (changed (lambda (t) (scatter! t 1 i 9))))
          "scatter-add!" (lambda (i) (changed (lambda (t) (scatter-add! t 1 i all-ones))))
          "take" (lambda (i) (take m i))
          "take-along-dim" (lambda (i) (take-along-dim m i 1))
          "tensor-ref" (lambda (i) (ref m i))
          "tensor-ref!" (lambda (i) (changed (lambda (t) (ref! t i 9))))
          "tensor-ref-pair" (lambda (i) (ref m i i))))

  (cond
    [(not (python-torch-available?))
     (printf "[indexing-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define twin (python-check "indexing.py"))
     (test-case "X11: every triple of specs reads, shares and writes as PyTorch's does"
       (for ([row (in-list (hash-ref twin 'indexed))])
         (with-check-info (['specs (hash-ref row 'specs)])
           (check-indexed row))))
     (test-case "X11: each op takes the index dtypes PyTorch's takes, and blames the caller"
       (for ([row (in-list (hash-ref twin 'by-dtype))])
         (define op (hash-ref row 'op))
         (define name (if (equal? op "tensor-ref-pair") "tensor-ref" op))
         (define index (twin-tensor (hash-ref row 'index)))
         (with-check-info (['op op] ['index-dtype (dtype index)])
           (check-outcome (hash-ref row 'result)
                          (blamed-here name)
                          (lambda () ((hash-ref ops op) index))))))]))
