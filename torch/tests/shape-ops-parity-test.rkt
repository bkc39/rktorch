#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/match match)
           (only-in rackunit check-equal? check-exn test-case with-check-info)
           (only-in "../foreign/addresses.rkt" tensor-storage-ptr)
           (only-in "../main.rkt"
                    chunk clone diag expand meshgrid numel one-hot repeat repeat-interleave split
                    split-with-sizes tensor? unbind unique)
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin twin-inputs))

  (define blamed-here (curry refused-by? "shape-ops-parity-test"))

  ;; whether a class fits is known only to libtorch, whose error names the op
  (define (refusal op)
    (if (equal? op "one-hot") #rx"^one-hot:" (blamed-here op)))

  (define ops
    (hash "chunk" chunk "clone" clone "diag" diag "expand" expand "meshgrid" meshgrid
          "one-hot" one-hot "repeat" repeat "repeat-interleave" repeat-interleave "split" split
          "split-with-sizes" split-with-sizes "unbind" unbind "unique" unique))

  (define ((argument inputs) a)
    (match a
      [(? string? name) (hash-ref inputs name)]
      [(? list?) (map (argument inputs) a)]
      ['null #f]
      [_ a]))

  (define (call row inputs)
    (define operation (hash-ref ops (hash-ref row 'op)))
    (define arguments (map (argument inputs) (hash-ref row 'args)))
    (define returned
      (match (hash-ref row 'opts)
        [(hash-table ('indexing indexing))
         (list (keyword-apply operation '(#:indexing) (list (string->symbol indexing)) arguments))]
        [(hash-table ('return_inverse inverse?) ('return_counts counts?))
         (call-with-values
          (lambda ()
            (keyword-apply operation '(#:return-counts? #:return-inverse?)
                           (list counts? inverse?) arguments))
          list)]
        [_ (list (apply operation arguments))]))
    (match returned
      [(list (? list? pieces)) pieces]
      [_ returned]))

  (define (shares? t row inputs)
    (define source
      (match (map (argument inputs) (hash-ref row 'args))
        [(list* (or (? tensor? t) (list* t _)) _) t]))
    (and (positive? (numel t)) (= (tensor-storage-ptr t) (tensor-storage-ptr source))))

  (cond
    [(not (python-torch-available?))
     (printf "[shape-ops-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define twin (python-check "shape_ops.py"))
     (define inputs (twin-inputs twin))
     (test-case "S16: the shape ops give, share and refuse what PyTorch's do"
       (for ([row (in-list (hash-ref twin 'cases))])
         (with-check-info (['case (hash-remove row 'result)])
           (match (hash-ref row 'result)
             ["refused" (check-exn (refusal (hash-ref row 'op)) (lambda () (call row inputs)))]
             [wants
              (define returned (call row inputs))
              (check-equal? (length returned) (length wants))
              (for-each check-twin returned wants)
              (check-equal? (map (lambda (t) (shares? t row inputs)) returned)
                            (hash-ref row 'shared))]))))]))
