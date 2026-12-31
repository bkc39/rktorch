#lang racket/base

(module+ test
  (require (only-in json json-null)
           (only-in racket/contract/base flat-contract-predicate)
           (only-in racket/function curry)
           (only-in racket/match match)
           (only-in rackunit check-equal? check-exn check-not-false with-check-info)
           (only-in "../foreign/ops.rkt" float-dtype-max)
           (only-in "../main.rkt" fill-value/c fill! full full-like item tensor zeros)
           (only-in "private/blame.rkt" refused-by?)
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" twin-value))

  (define blamed-here (curry refused-by? "fill-value-parity-test"))

  (define (check-stores make expected refusal)
    (match expected
      ["refused" (check-exn refusal make)]
      [_ (check-equal? (item (make)) (twin-value expected))]))

  (define (check-fills v dtype expected)
    (define like (zeros 1 #:dtype dtype))
    (check-equal? ((flat-contract-predicate (fill-value/c dtype)) v)
                  (not (equal? expected "refused")))
    (check-stores (lambda () (full v 1 #:dtype dtype)) expected (blamed-here "full"))
    (check-stores (lambda () (full-like like v)) expected (blamed-here "full-like"))
    (check-stores (lambda () (fill! like v #:return-self? #t)) expected (blamed-here "fill!")))

  (define (check-probe dtype row)
    (define v (string->number (hash-ref row 'value)))
    (define rounds? (hash-ref row 'rounds))
    (with-check-info (['dtype dtype] ['value v])
      (check-not-false (or (not rounds?) (memq dtype '(float16 bfloat16)))
                  "only a half fills from past its largest finite value")
      (check-equal? (hash-ref row 'full) (hash-ref row 'fill_))
      (check-fills v dtype (if rounds? "refused" (hash-ref row 'full)))
      (define built (hash-ref row 'tensor))
      (unless (equal? built (json-null))
        (check-stores (lambda () (tensor (list v) #:dtype dtype)) built #rx"^tensor: "))))

  (cond
    [(not (python-torch-available?))
     (printf "[fill-value-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (define j (python-check "fill_value_ranges.py"))
     (check-equal? float-dtype-max
                   (for/hasheq ([(dtype m) (in-hash (hash-ref j 'max))])
                     (values dtype (string->number m)))
                   "each float dtype's limit is torch.finfo(dtype).max")
     (for* ([(dtype rows) (in-hash (hash-ref j 'probes))]
            [row (in-list rows)])
       (check-probe dtype row))]))
