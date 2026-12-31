#lang racket/base

(module+ test
  (require (only-in racket/function curry)
           (only-in racket/match match)
           (only-in rackunit check-exn test-case with-check-info)
           (only-in "../main.rkt" arange full make-generator manual-seed! randint)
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

  (define (drawn row)
    (define low+high (map argument (hash-ref row 'args)))
    (define dtype (string->symbol (hash-ref row 'dtype)))
    (define seed (hash-ref row 'seed))
    (match (hash-ref row 'stream)
      ["global"
       (manual-seed! seed)
       (apply randint (append low+high '((5))) #:dtype dtype)]
      ["own" (apply randint (append low+high '((5)))
                    #:dtype dtype #:generator (make-generator seed))]))

  (cond
    [(not (python-torch-available?))
     (printf "[creation-inference-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define twin (python-check "creation_inference.py"))
     (define (check-rows key made)
       (for ([row (in-list (hash-ref twin key))])
         (with-check-info (['case (hash-remove row 'result)])
           (match (hash-ref row 'result)
             ["refused" (check-exn (blamed-here (hash-ref row 'op)) (lambda () (made row)))]
             [(list want) (check-twin (made row) want)]))))
     (test-case "arange and full infer, store and refuse as PyTorch's do"
       (check-rows 'inferred call))
     (test-case "randint draws what PyTorch's draws for a seed, and refuses what it refuses"
       (check-rows 'drawn drawn))]))
