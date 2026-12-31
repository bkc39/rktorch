#lang racket/base

;; Runner + tests for the literate torch/scribblings/examples/05-mnist.rkt.

(module twin racket/base
  (require (only-in racket/runtime-path #%datum define-runtime-path))
  (provide mnist-twin)
  (define-runtime-path mnist-twin "../python/05_mnist.py"))

(module+ main
  (require torch/scribblings/examples/05-mnist
           (only-in "private/env.rkt" env-number))
  ;; The headline run: full MNIST (downloads + caches), ~98% on a GPU. Pass
  ;; EPOCHS to override. Use run-example for the quick offline smoke instead.
  (define epochs (env-number "EPOCHS" 3))
  (printf "device: ~a\n" (pick-device))
  (printf "test acc ~a\n" (train-mnist #:epochs epochs)))

(module+ test
  (require (except-in racket/list argmax argmin flatten take)
           (only-in racket/math nan?)
           rackunit
           torch
           torch/data/loader
           torch/nn
           torch/scribblings/examples/05-mnist
           (only-in torch/train fit run-metric)
           (only-in torch/vision/mnist load-mnist-fixture))
  ;; Deterministic, offline: 5 full-batch steps on the committed fixture.
  (define-values (losses classifier trained-on) (run-example #:device 'cpu))
  (check-equal? trained-on 'cpu)
  (check-equal? (length losses) 5)
  (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) losses)
              (format "non-finite loss: ~a" losses))
  (check-true (< (last losses) (first losses))
              (format "losses did not decrease: ~a" losses))
  (define hand-losses
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (hxs hys) (load-mnist-fixture))
      (define net (convnet))
      (define opt (adam (parameters net) #:lr 0.001))
      (for/list ([_ (in-range 5)])
        (zero-grads! opt)
        (define loss (cross-entropy (net hxs) hys))
        (backward! loss)
        (step! opt)
        (item loss))))
  (check-equal? losses hand-losses)
  (check-equal? (map car (named-parameters classifier))
                '("net.0.conv.weight" "net.0.conv.bias"
                  "net.1.conv.weight" "net.1.conv.bias"
                  "net.3.weight" "net.3.bias" "net.5.weight" "net.5.bias"))
  (check-equal? (map tensor-shape (parameters classifier))
                '((16 1 3 3) (16) (32 16 3 3) (32)
                  (128 800) (128) (10 128) (10)))
  (define-values (xs ys) (load-mnist-fixture))
  (define acc (test-accuracy classifier xs ys))
  (check-true (and (> acc 0.1) (<= acc 1.0))
              (format "accuracy out of expected range: ~a" acc))
  (check-true (layer-training? classifier)
              "test-accuracy left the classifier in eval mode")
  (define hand-acc
    (in-eval-mode classifier
      (with-no-grad
        (/ (~> (classifier xs) (argmax 1) (eq ys) sum item) (length xs)))))
  (check-= acc hand-acc 1e-6 "test-accuracy is the share of argmax hits")
  (check-= (test-accuracy classifier xs ys #:batch 100) acc 1e-6
           "test-accuracy sums its hits across batches, the last one short")
  (define fixture (dataloader (tensor-dataset xs ys) #:batch-size 64))
  (define r (fit classifier fixture #:val fixture #:max-epochs 1 #:logger #f
                 #:num-sanity-val-steps 0))
  (check-= (run-metric r 'val/acc) (test-accuracy classifier xs ys) 1e-6)
  ;; Device RNG streams differ from the CPU's, so the on-device arm checks
  ;; convergence, never equality with the CPU losses above.
  (define accel (accelerator-if-available))
  (unless (eq? (device-type accel) 'cpu)
    (define-values (a-losses a-classifier _a-dev)
      (run-example #:device accel))
    (check-equal? (device (car (parameters a-classifier))) accel)
    (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) a-losses)
                (format "non-finite loss on ~a: ~a" accel a-losses))
    (check-true (< (last a-losses) (first a-losses))
                (format "~a losses did not decrease: ~a" accel a-losses))))

(module+ test
  (require (only-in racket/file make-parent-directory*)
           (only-in racket/runtime-path #%datum define-runtime-path)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/tests/private/python-env
                    check-training-twin python-check python-cuda-available?
                    python-torch-available? tol)
           (only-in (submod ".." twin) mnist-twin))

  (define-runtime-path examples-dir "..")

  (test-case "the twin resolves beside a copied runner, not beside python-env"
    (with-temporary-directory (root)
      (for ([rel (in-list '("test/05-mnist.rkt" "test/private/env.rkt"
                            "python/05_mnist.py"))])
        (define copy (build-path root "examples" rel))
        (make-parent-directory* copy)
        (copy-file (build-path examples-dir rel) copy))
      (define runner (build-path root "examples" "test" "05-mnist.rkt"))
      (define twin (dynamic-require `(submod ,runner twin) 'mnist-twin))
      (check-equal? (simplify-path twin)
                    (build-path root "examples" "python" "05_mnist.py"))
      (check-true (file-exists? twin))))

  (define (train-on device)
    (define-values (losses classifier _device) (run-example #:device device))
    (values losses
            (cat (for/list ([p (in-list (parameters classifier))])
                   (reshape p -1)))))

  (define (check-shuffle-twin)
    (define js (python-check "mnist_shuffle.py"))
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (sxs sys) (load-mnist-fixture))
      (define snet (convnet))
      (define sopt (adam (parameters snet) #:lr 0.001))
      (define sloader
        (dataloader (tensor-dataset sxs sys) #:batch-size 64 #:shuffle? #t
                    #:generator (make-generator 0)))
      (define slosses
        (for/list ([(_epoch xb yb) (in-epochs sloader 2)])
          (zero-grads! sopt)
          (define loss (cross-entropy (snet xb) yb))
          (backward! loss)
          (step! sopt)
          (item loss)))
      (check-equal? (length slosses) (length (hash-ref js 'losses)))
      (for ([r (in-list slosses)] [p (in-list (hash-ref js 'losses))]
            [i (in-naturals)])
        (check-= r p tol (format "mnist shuffle twin: loss ~a" i)))
      (for ([r (in-list (append-map tensor->list (parameters snet)))]
            [p (in-list (hash-ref js 'params))]
            [i (in-naturals)])
        (check-= r p tol (format "mnist shuffle twin: parameter ~a" i)))))

  (cond
    [(not (python-torch-available?))
     (displayln "[05-mnist] parity skipped: python3 `torch` not available")]
    [else
     (check-training-twin "05_mnist" mnist-twin train-on 'cpu tol)
     (when (and (cuda-available?) (python-cuda-available?))
       (check-training-twin "05_mnist" mnist-twin train-on 'cuda 5e-3))
     (check-shuffle-twin)]))
