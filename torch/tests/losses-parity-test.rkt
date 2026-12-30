#lang racket/base

(module+ test
  (require (only-in rackunit test-case)
           "../nn.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin-cases))

  (define ops
    (hash "mse-loss" mse-loss
          "l1-loss" l1-loss
          "smooth-l1-loss" smooth-l1-loss
          "huber-loss" huber-loss
          "kl-div" kl-div
          "binary-cross-entropy" binary-cross-entropy
          "binary-cross-entropy-with-logits" binary-cross-entropy-with-logits
          "cross-entropy" cross-entropy
          "nll-loss" nll-loss
          "ctc-loss" ctc-loss))

  (cond
    [(not (python-torch-available?))
     (printf "[losses-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "the losses have PyTorch's values, dtypes, shapes and refusals"
       (check-twin-cases (python-check "losses.py") ops #:near (hash-keys ops)))]))
