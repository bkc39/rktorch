#lang racket/base

(module+ test
  (require (only-in json json-null)
           (only-in racket/match match)
           (only-in rackunit check-equal? check-exn test-case with-check-info)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin twin-tensor))

  (define ((over f) t dim keepdim? _row)
    (f t dim #:keepdim? keepdim?))

  (define ((typed f) t dim keepdim? row)
    (match (hash-ref row 'dtype #f)
      [#f (f t dim #:keepdim? keepdim?)]
      [name (f t dim #:keepdim? keepdim? #:dtype (string->symbol name))]))

  (define ((corrected f) t dim keepdim? row)
    (f t dim #:correction (string->number (hash-ref row 'correction)) #:keepdim? keepdim?))

  (define ((extremum f) t dim keepdim? _row)
    (if dim (f t dim #:keepdim? keepdim?) (f t)))

  (define ((ordered f) t dim keepdim? row)
    (define order (hash-ref row 'order))
    (f t (or (string->number order) (string->symbol order)) dim #:keepdim? keepdim?))

  (define reductions
    (hash "sum" (typed sum)
          "mean" (typed mean)
          "std" (corrected std)
          "var" (corrected var)
          "amax" (over amax)
          "amin" (over amin)
          "all" (over all)
          "tensor-any" (over tensor-any)
          "logsumexp" (over logsumexp)
          "prod" (typed prod)
          "max" (extremum max)
          "min" (extremum min)
          "argmax" (over argmax)
          "argmin" (over argmin)
          "cumsum" (lambda (t dim _keepdim? _row) (cumsum t dim))
          "norm" (ordered norm)
          "linalg-vector-norm" (ordered linalg-vector-norm)))

  (define exact-ops '("amax" "amin" "all" "tensor-any" "max" "min" "argmax" "argmin"))

  (define (check-case row inputs)
    (define op (hash-ref row 'op))
    (define dim (hash-ref row 'dim))
    (define (ours)
      ((hash-ref reductions op) (hash-ref inputs (hash-ref row 'input))
                                (if (eq? dim (json-null)) #f dim)
                                (hash-ref row 'keepdim)
                                row))
    (with-check-info (['case (hash-remove row 'result)])
      (match (hash-ref row 'result)
        ["refused" (check-exn exn:fail? ours)]
        [expected
         (define got (call-with-values ours list))
         (check-equal? (length got) (length expected))
         (for ([t (in-list got)] [want (in-list expected)])
           (check-twin t want #:ulps (if (member op exact-ops) 0 4)))])))

  (define tie-gradients
    (hasheq 'amax amax
            'amin amin
            'max (lambda (x) (let-values ([(best _where) (max x 0)]) best))
            'min (lambda (x) (let-values ([(least _where) (min x 0)]) least))
            'prod prod
            'std std))

  (cond
    [(not (python-torch-available?))
     (printf "[reductions-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define j (python-check "reductions.py"))
     (define inputs
       (for/hash ([(name t) (in-hash (hash-ref j 'inputs))])
         (values (symbol->string name) (twin-tensor t))))
     (test-case "a reduction over dimensions is PyTorch's in value, dtype and shape"
       (for ([row (in-list (hash-ref j 'cases))])
         (check-case row inputs)))
     (test-case "gradients at ties, a zero and equal elements are PyTorch's"
       (for ([(op row) (in-hash (hash-ref j 'gradients))])
         (define x (~> (hash-ref row 'input) twin-tensor requires-grad!))
         (backward! ((hash-ref tie-gradients op) x))
         (with-check-info (['op op])
           (check-twin (grad x) (hash-ref row 'gradient)))))]))
