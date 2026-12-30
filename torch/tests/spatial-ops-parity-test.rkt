#lang racket/base

(module+ test
  (require (only-in rackunit test-case)
           "../main.rkt"
           (only-in "private/python-env.rkt" python-check python-torch-available?)
           (only-in "private/twin-tensors.rkt" check-twin-cases))

  (define ops
    (hash "pad" pad
          "interpolate" interpolate
          "avg-pool1d" avg-pool1d
          "avg-pool2d" avg-pool2d
          "max-pool2d" max-pool2d
          "adaptive-avg-pool2d" adaptive-avg-pool2d
          "pixel-shuffle" pixel-shuffle
          "cosine-similarity" cosine-similarity
          "elu" elu
          "softplus" softplus))

  (cond
    [(not (python-torch-available?))
     (printf "[spatial-ops-parity-test] skipped: python3 `torch` not available ~a\n"
             "(run inside the default `nix develop`)")]
    [else
     (test-case "the spatial ops and activations have PyTorch's values and refusals"
       (check-twin-cases
        (python-check "spatial_ops.py") ops
        #:near '("interpolate" "avg-pool1d" "avg-pool2d" "adaptive-avg-pool2d"
                 "cosine-similarity" "elu" "softplus")))]))
