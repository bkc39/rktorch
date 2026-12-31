#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/match match)
           (only-in rackunit check-exn test-case with-check-info)
           (only-in "../main.rkt" arange full)
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin))

  (define blamed-here (curry refused-by? "creation-inference-parity-test"))

  (define (argument a)
    (if (boolean? a) a (string->number a)))

  (define (call row)
    (define arguments (map argument (hash-ref row 'args)))
    (define-values (operation given)
      (match (hash-ref row 'op)
        ["arange" (values arange arguments)]
        ["full" (values full (append arguments '(2)))]))
    (define tracked? (hash-ref row 'tracked))
    (match (hash-ref row 'dtype)
      [(? string? name)
       (keyword-apply operation '(#:dtype #:requires-grad?)
                      (list (string->symbol name) tracked?) given)]
      [_ (keyword-apply operation '(#:requires-grad?) (list tracked?) given)]))

  (cond
    [(not (python-torch-available?))
     (printf "[creation-inference-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "arange and full infer, store and refuse as PyTorch's do"
       (for ([row (in-list (python-check "creation_inference.py"))])
         (with-check-info (['case (hash-remove row 'result)])
           (match (hash-ref row 'result)
             ["refused" (check-exn (blamed-here (hash-ref row 'op)) (lambda () (call row)))]
             [(list want) (check-twin (call row) want)]))))]))
