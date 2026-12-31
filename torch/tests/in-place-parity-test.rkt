#lang racket/base

(module+ test
  (require (only-in rackunit test-case)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin-cases))

  (define (on-copy change!)
    (make-keyword-procedure
     (lambda (kws vals t . arguments)
       (define copy (empty-like t))
       (copy! copy t)
       (keyword-apply change! kws vals copy arguments)
       copy)))

  (define ops
    (hash "add!" (on-copy add!)
          "sub!" (on-copy sub!)
          "mul!" (on-copy mul!)
          "sin!" (on-copy sin!)
          "fill!" (on-copy fill!)))

  (cond
    [(not (python-torch-available?))
     (printf "[in-place-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "an op in place leaves PyTorch's values, at the receiver's dtype and shape"
       (check-twin-cases (python-check "in_place.py") ops #:near '("sin!")))]))
