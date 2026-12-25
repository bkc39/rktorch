#lang racket/base

;; Runner + tests for the literate torch/scribblings/examples/10-dcgan.rkt.

(require (except-in racket/list argmax flatten take)
         (only-in racket/math nan?)
         torch
         torch/nn
         torch/scribblings/examples/10-dcgan)

(module+ main
  (require (only-in "private/env.rkt" env-number))
  ;; The headline run: full MNIST, mean discriminator and generator losses
  ;; per epoch, a 10x10 sample grid per epoch under OUT. Pass EPOCHS to
  ;; override.
  (define epochs (env-number "EPOCHS" 5))
  (define out (getenv "OUT"))
  (printf "device: ~a\n" (pick-device))
  (for ([losses (in-list (train-dcgan #:epochs epochs #:out out))]
        [epoch (in-naturals 1)])
    (printf "epoch ~a: d ~a g ~a\n" epoch (car losses) (cadr losses))
    (flush-output)))

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/match match-define)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           torch/data/loader
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/tests/private/comparable layer-bytes)
           (only-in torch/vision/ppm image-grid write-ppm)
           (only-in "private/chapter-on-fixtures.rkt"
                    chapter-on-fixtures training-rows)
           (prefix-in fixture: "private/fixture-datasets.rkt")
           (only-in "private/training-twin.rkt"
                    batch-norm-tolerance check-twin flat-parameters))

  (define (hand-step! gen disc opt-g opt-d xs)
    (define n (length xs))
    (define real (- (* xs 2.0) 1.0))
    (define fake (gen (randn n 100)))
    (zero-grads! opt-d)
    (define d-loss
      (+ (binary-cross-entropy-with-logits (disc real) (ones n 1))
         (binary-cross-entropy-with-logits (disc (detach fake)) (zeros n 1))))
    (backward! d-loss)
    (step! opt-d)
    (zero-grads! opt-g)
    (define g-loss (binary-cross-entropy-with-logits (disc fake) (ones n 1)))
    (backward! g-loss)
    (step! opt-g)
    (list (item d-loss) (item g-loss)))

  (define paper-rate 2e-4)

  (define (paper-adam net)
    (adam (parameters net) #:lr paper-rate #:beta1 0.5))

  (define (hand-run-example)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (all-xs _ys) (fixture:load-mnist-fixture))
      (define xs (narrow all-xs 0 0 16))
      (define gen (generator))
      (define disc (discriminator))
      (define opt-g (paper-adam gen))
      (define opt-d (paper-adam disc))
      (manual-seed! 0)
      (values (for/list ([_ (in-range 3)])
                (hand-step! gen disc opt-g opt-d xs))
              gen
              disc)))

  (define (hand-train-dcgan #:epochs epochs #:batch batch #:out [out #f])
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (xs _ys) (fixture:load-mnist 'train))
      (define loader
        (dataloader (tensor-dataset xs) #:batch-size batch #:shuffle? #t
                    #:drop-last? #t #:generator (make-generator 0)))
      (define gen (generator))
      (define disc (discriminator))
      (define opt-g (paper-adam gen))
      (define opt-d (paper-adam disc))
      (define fixed-z (randn 100 100))
      (for/list ([epoch (in-range 1 (add1 epochs))])
        (define steps
          (for/list ([(xb) (in-dataloader loader)])
            (hand-step! gen disc opt-g opt-d xb)))
        (when out
          (define samples (in-eval-mode gen (with-no-grad (gen fixed-z))))
          (write-ppm (build-path out (format "dcgan-epoch-~a.ppm" epoch))
                     (image-grid samples #:columns 10) #:range '(-1 1)))
        steps)))

  (define (mean-losses steps)
    (match-define (list (list d-losses g-losses) ...) steps)
    (list (/ (apply + d-losses) (length steps))
          (/ (apply + g-losses) (length steps))))

  (define (grids dir)
    (for/list ([file (in-list (directory-list dir))])
      (cons (path->string file) (file->bytes (build-path dir file)))))

  (define (finite? l) (and (rational? l) (not (nan? l))))
  (define-values (d-losses g-losses gen disc trained-on)
    (run-example #:device 'cpu #:batch 16))
  (check-equal? trained-on 'cpu)
  (check-equal? (length d-losses) 3)
  (check-equal? (length g-losses) 3)

  (test-case "run-example is the hand loop, bit for bit"
    (define-values (steps hand-gen hand-disc) (hand-run-example))
    (check-equal? (map list d-losses g-losses) steps)
    (check-true (equal? (map layer-bytes (list gen disc))
                        (map layer-bytes (list hand-gen hand-disc)))
                "the trained weights and buffers"))

  (test-case "two epochs of the headline recipe are the hand loop, bit for bit"
    (define train-on-fixtures (chapter-on-fixtures "10-dcgan" 'train-dcgan))
    (with-temporary-directory (hand-out)
      (with-temporary-directory (out)
        (define epochs
          (hand-train-dcgan #:epochs 2 #:batch 16 #:out hand-out))
        (check-equal? (map length epochs) '(3 3))
        (check-equal?
         (train-on-fixtures #:epochs 2 #:batch 16 #:out out #:device 'cpu)
         (map mean-losses epochs))
        (check-equal? (length (grids hand-out)) 2)
        (check-true (equal? (grids out) (grids hand-out))
                    "the sample grid after each epoch"))))

  (test-case "the headline run is five epochs of 128, and writes no grid unasked"
    (define train-on-fixtures (chapter-on-fixtures "10-dcgan" 'train-dcgan))
    (with-temporary-directory (empty-directory)
      (parameterize ([current-directory empty-directory]
                     [training-rows 128])
        (check-equal? (train-on-fixtures #:device 'cpu)
                      (map mean-losses
                           (hand-train-dcgan #:epochs 5 #:batch 128)))
        (check-equal? (directory-list) '() "files written unasked"))))

  (check-true (andmap finite? (append d-losses g-losses))
              (format "non-finite loss: ~a ~a" d-losses g-losses))
  (check-equal? (map car (named-parameters gen))
                '("fc.weight" "bn0.weight" "bn0.bias"
                  "up1.weight" "bn1.weight" "bn1.bias"
                  "up2.weight" "up2.bias"))
  (check-equal? (map tensor-shape (parameters disc))
                '((64 1 4 4) (64) (128 64 4 4) (128) (128) (1 6272) (1)))
  (check-equal? (tensor-shape (gen (randn 4 100))) '(4 1 28 28))
  (check-equal? (tensor-shape (disc (randn 4 1 28 28))) '(4 1))
  (define samples (in-eval-mode gen (with-no-grad (gen (randn 2 100)))))
  (check-true (for/and ([v (in-list (tensor->list samples))])
                (<= -1.0 v 1.0))
              "tanh keeps the images in [-1, 1]")
  (check-true (layer-training? gen))
  ;; Device RNG streams differ from the CPU's for the init, so the on-device
  ;; arm checks that both losses stay finite, never equality.
  (define accel (accelerator-if-available))
  (unless (eq? (device-type accel) 'cpu)
    (define-values (a-d a-g a-gen _a-disc _a-dev)
      (run-example #:device accel #:batch 16 #:steps 2))
    (check-equal? (device (car (parameters a-gen))) accel)
    (check-true (andmap finite? (append a-d a-g))
                (format "non-finite loss on ~a: ~a ~a" accel a-d a-g)))

  (define-runtime-path dcgan-twin "../python/10_dcgan.py")
  (define lost-step-tolerance (/ paper-rate 20))
  (define (train-on device)
    (define-values (ds gs trained-gen trained-disc _device)
      (run-example #:device device))
    (values (append-map list ds gs) (flat-parameters trained-gen trained-disc)))
  (check-twin "10_dcgan" dcgan-twin train-on
              #:tolerance batch-norm-tolerance
              #:mean-tolerance lost-step-tolerance))
