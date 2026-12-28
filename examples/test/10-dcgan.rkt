#lang racket/base

;; Runner + tests for the literate torch/scribblings/examples/10-dcgan.rkt.

(module+ main
  (require (only-in racket/match match-define)
           torch/scribblings/examples/10-dcgan
           (only-in "private/env.rkt" env-number))
  (define epochs (env-number "EPOCHS" 5))
  (define out (getenv "OUT"))
  (printf "device: ~a\n" (pick-device))
  (define-values (rows _gan) (train-dcgan #:epochs epochs #:out out))
  (for ([row (in-list rows)] [epoch (in-naturals 1)])
    (match-define (list d g) row)
    (printf "epoch ~a: d ~a g ~a\n" epoch d g)))

(module+ test
  (require (only-in racket/file file->bytes)
           (only-in racket/flonum flsingle)
           (only-in racket/list append* first last)
           (only-in racket/match match-define)
           (only-in racket/math nan?)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           torch
           torch/data/loader
           torch/nn
           (only-in torch/private/util with-temporary-directory)
           torch/scribblings/examples/10-dcgan
           (only-in torch/tests/private/comparable layer-bytes)
           (only-in torch/train
                    fit lambda-callback run-epoch run-global-step run-optimizers
                    run-trainer)
           (only-in torch/vision/image read-image)
           (only-in torch/vision/ppm image-grid write-ppm)
           (only-in "private/chapter-on-fixtures.rkt"
                    chapter-on-fixtures grid-maker training-rows)
           (prefix-in fixture: "private/fixture-datasets.rkt")
           (only-in "private/training-twin.rkt"
                    batch-norm-tolerance check-twin flat-parameters)
           (only-in "../../scripts/dcgan-results.rkt"
                    dcgan-record delete-grids! rows-with-norms)
           (only-in "../../scripts/read-ppm.rkt" read-ppm)
           (only-in "../../scripts/write-png.rkt" write-png))

  (struct hand-step (losses norms))

  (define (gradient-norm net)
    (for*/fold ([squares 0.0] #:result (sqrt squares))
               ([p (in-list (parameters net))])
      (+ squares (~> (grad p) (to-dtype 'float64) (pow 2) sum item))))

  (define (hand-step! gen disc opt-g opt-d xs)
    (define n (length xs))
    (define real (- (* xs 2.0) 1.0))
    (define fake (gen (randn n 100)))
    (zero-grads! opt-d)
    (define d-loss
      (+ (binary-cross-entropy-with-logits (disc real) (ones n 1))
         (binary-cross-entropy-with-logits (disc (detach fake)) (zeros n 1))))
    (backward! d-loss)
    (define disc-norm (gradient-norm disc))
    (step! opt-d)
    (zero-grads! opt-g)
    (define g-loss (binary-cross-entropy-with-logits (disc fake) (ones n 1)))
    (backward! g-loss)
    (step! opt-g)
    (hand-step (list (item d-loss) (item g-loss))
               (list disc-norm (gradient-norm gen))))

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
                (hand-step-losses (hand-step! gen disc opt-g opt-d xs)))
              (map layer-bytes (list gen disc)))))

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
      (define epochs-of-steps
        (for/list ([epoch (in-range 1 (add1 epochs))])
          (define steps
            (for/list ([_ (in-range (dataloader-length loader))]
                       [(xb) (in-dataloader loader)])
              (hand-step! gen disc opt-g opt-d xb)))
          (when out
            (define samples (in-eval-mode gen (with-no-grad (gen fixed-z))))
            (write-ppm (build-path out (format "dcgan-epoch-~a.ppm" epoch))
                       (image-grid samples #:columns 10) #:range '(-1 1)))
          steps))
      (values epochs-of-steps (map layer-bytes (list gen disc)))))

  (define (float32-mean losses)
    (for/fold ([total 0.0] #:result (flsingle (/ total (length losses))))
              ([loss (in-list losses)])
      (flsingle (+ total loss))))

  (define (mean-losses steps)
    (match-define (list (list d-losses g-losses) ...) (map hand-step-losses steps))
    (map float32-mean (list d-losses g-losses)))

  (define (networks gan)
    (for/list ([name (in-list '("gen" "disc"))])
      (layer-bytes (child-ref gan name))))

  (define train-on-fixtures (chapter-on-fixtures "10-dcgan" 'train-dcgan))

  (define (step-recorder)
    (define steps '())
    (define (record! r d-loss g-loss _xb)
      (set! steps (cons (list (run-epoch r) (item d-loss) (item g-loss)) steps)))
    (values (lambda-callback #:on-train-batch-end record!)
            (lambda () (reverse steps))))

  (define (check-is-hand-loop rows losses weights epochs hand-weights)
    (check-equal? losses
                  (for*/list ([(steps epoch) (in-indexed epochs)]
                              [step (in-list steps)])
                    (cons epoch (hand-step-losses step)))
                  "the losses of every step")
    (check-true (equal? weights hand-weights) "the trained weights and buffers")
    (check-equal? rows (map mean-losses epochs) "the mean losses"))

  (define (grids dir)
    (for/list ([file (in-list (directory-list dir))])
      (cons (path->string file) (file->bytes (build-path dir file)))))

  (define (finite? l) (and (rational? l) (not (nan? l))))
  (define-values (losses gan trained-on)
    (run-example #:device 'cpu #:batch 16))
  (define gen (child-ref gan "gen"))
  (define disc (child-ref gan "disc"))
  (check-equal? trained-on 'cpu)
  (check-equal? (length losses) 3)

  (test-case "run-example is the hand loop, bit for bit"
    (define-values (steps hand-weights) (hand-run-example))
    (check-equal? losses steps)
    (check-true (equal? (networks gan) hand-weights)
                "the trained weights and buffers"))

  (test-case "two epochs of the headline recipe are the hand loop, bit for bit"
    (with-temporary-directory (hand-out)
      (with-temporary-directory (out)
        (define-values (epochs hand-weights)
          (hand-train-dcgan #:epochs 2 #:batch 16 #:out hand-out))
        (check-equal? (map length epochs) '(3 3))
        (define-values (recorder losses) (step-recorder))
        (define tracked '())
        (define (grid-of images #:columns columns)
          (set! tracked (cons (requires-grad? images) tracked))
          (image-grid images #:columns columns))
        (define-values (rows gan)
          (parameterize ([grid-maker grid-of])
            (train-on-fixtures #:epochs 2 #:batch 16 #:out out #:device 'cpu
                               #:callbacks (list recorder))))
        (check-is-hand-loop rows (losses) (networks gan) epochs hand-weights)
        (check-true (layer-training? (child-ref gan "gen")) "back in training mode")
        (check-equal? tracked '(#f #f) "whether the sampled images keep a graph")
        (check-equal? (length (grids hand-out)) 2)
        (check-true (equal? (grids out) (grids hand-out))
                    "the sample grid after each epoch"))))

  (test-case "the headline run is five epochs of 128, and writes no file unasked"
    (with-temporary-directory (empty-directory)
      (parameterize ([current-directory empty-directory]
                     [training-rows 128])
        (define-values (recorder losses) (step-recorder))
        (define-values (rows gan)
          (train-on-fixtures #:device 'cpu #:callbacks (list recorder)))
        (define-values (epochs hand-weights)
          (hand-train-dcgan #:epochs 5 #:batch 128))
        (check-is-hand-loop rows (losses) (networks gan) epochs hand-weights)
        (check-equal? (directory-list) '() "files written unasked"))))

  (test-case "the discriminator steps first, and leaves the generator's gradients"
    (define events '())
    (define (note! . event)
      (set! events (cons event events)))
    (define (network r opt)
      (match-define (list opt-g _) (run-optimizers r))
      (if (eq? opt opt-g) 'gen 'disc))
    (define generator-gradients #f)
    (define (gradients r)
      (define gen (child-ref (run-trainer r) "gen"))
      (for/list ([p (in-list (parameters gen))])
        (define slope (maybe-grad p))
        (and slope (tensor->bytes slope))))
    (define steps #f)
    (define-values (_rows _gan)
      (train-on-fixtures
       #:epochs 1 #:batch 16 #:device 'cpu
       #:callbacks
       (list (lambda-callback
              #:on-train-batch-start
              (lambda (r _xb) (set! generator-gradients (gradients r)))
              #:on-train-batch-end
              (lambda (r _d-loss _g-loss _xb) (set! steps (run-global-step r)))
              #:on-before-zero-grad
              (lambda (r opt) (note! 'zero (network r opt)))
              #:on-before-optimizer-step
              (lambda (r opt)
                (define owner (network r opt))
                (note! 'step owner)
                (check-equal? (equal? (gradients r) generator-gradients)
                              (eq? owner 'disc)
                              "whether the generator's gradients are unchanged"))))))
    (check-equal? (reverse events)
                  (append* (for/list ([_ (in-range 3)])
                             '((zero disc) (step disc) (zero gen) (step gen)))))
    (check-equal? steps 6 "two optimizer steps a batch"))

  (test-case "the script's rows are the losses and each network's norm at the last step"
    (define-values (epochs _weights) (hand-train-dcgan #:epochs 2 #:batch 16))
    (define rows
      (rows-with-norms
       (lambda (callbacks)
         (train-on-fixtures #:epochs 2 #:batch 16 #:device 'cpu
                            #:callbacks callbacks))))
    (check-equal? (length rows) (length epochs))
    (for ([row (in-list rows)] [steps (in-list epochs)])
      (match-define (list d g disc-norm gen-norm) row)
      (match-define (list hand-disc-norm hand-gen-norm) (hand-step-norms (last steps)))
      (check-equal? (list d g) (mean-losses steps))
      (check-within (/ disc-norm hand-disc-norm) 1.0 1e-5 "the discriminator's norm")
      (check-within (/ gen-norm hand-gen-norm) 1.0 1e-5 "the generator's norm")))

  (test-case "a rerun of the script deletes this record's grids and nothing else"
    (with-temporary-directory (dir)
      (define others
        '("dcgan-epoch-1.png.bak" "dcgan.rktd" "other-dcgan-epoch-1.png"
                                  "style-transfer.png"))
      (for ([name (in-list (list* "dcgan-epoch-1.png" "dcgan-epoch-12.png" others))])
        (call-with-output-file (build-path dir name) void))
      (delete-grids! dir)
      (check-equal? (map path->string (directory-list dir)) others)))

  (test-case "the figure is the grid the chapter wrote, pixel for pixel"
    (with-temporary-directory (dir)
      (define ppm (build-path dir "grid.ppm"))
      (define png (build-path dir "grid.png"))
      (define image (~> (arange 60) (reshape 3 4 5) (to-dtype 'uint8)))
      (write-ppm ppm image)
      (check-equal? (tensor-shape (read-ppm ppm)) '(3 4 5))
      (check-equal? (tensor->list (read-ppm ppm)) (tensor->list image))
      (write-png png (read-ppm ppm))
      (check-equal? (tensor->list (read-image png #:mode 'rgb)) (tensor->list image))))

  (test-case "the record is strings and numbers, one row per epoch"
    (define record
      (dcgan-record '((0.34812 2.95 1.5 2.5) (0.3 2.5 1.0 2.0)) (cpu-device) 61.26
                    #:commit "0123abcd"))
    (check-equal? (hash-ref record 'epochs)
                  '((1 0.3481 2.95 1.5 2.5) (2 0.3 2.5 1.0 2.0)))
    (check-equal? (hash-ref record 'seconds) 61.3)
    (check-equal? (hash-ref record 'hardware) "cpu")
    (check-regexp-match #rx"^EPOCHS=2 " (hash-ref record 'command))
    (for ([(key value) (in-hash record)] #:unless (eq? key 'epochs))
      (check-true (or (string? value) (real? value)) (format "~a: ~s" key value))))

  (check-true (andmap finite? (append* losses))
              (format "non-finite loss: ~a" losses))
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
    (define-values (a-losses a-gan _a-dev)
      (run-example #:device accel #:batch 16 #:steps 2))
    (check-equal? (device (first (parameters a-gan))) accel)
    (check-equal? (length a-losses) 2)
    (check-true (andmap finite? (append* a-losses))
                (format "non-finite loss on ~a: ~a" accel a-losses))

    (test-case "a trainer built on the CPU trains on the accelerator"
      (define-values (moved xs)
        (with-default-device 'cpu
          (manual-seed! 0)
          (define-values (all-xs _ys) (fixture:load-mnist-fixture))
          (values (DCGAN) (narrow all-xs 0 0 16))))
      (check-equal? (device (first (parameters moved))) (cpu-device))
      (define-values (recorder steps) (step-recorder))
      (manual-seed! 0)
      (fit moved
           (dataloader (tensor-dataset xs) #:batch-size 16
                       #:generator (make-generator 0))
           #:device accel #:max-epochs 3 #:logger #f #:callbacks (list recorder))
      (for ([p (in-list (parameters moved))])
        (check-equal? (device p) accel))
      (check-equal? (length (steps)) (length losses))
      (for ([step (in-list (steps))] [cpu-losses (in-list losses)])
        (check-within (cdr step) cpu-losses 5e-3 "the CPU run's losses"))))

  (define-runtime-path dcgan-twin "../python/10_dcgan.py")
  (define lost-step-tolerance (/ paper-rate 20))
  (define (train-on device)
    (define-values (step-losses trained _device) (run-example #:device device))
    (values (append* step-losses) (flat-parameters trained)))
  (check-twin "10_dcgan" dcgan-twin train-on
              #:tolerance batch-norm-tolerance
              #:mean-tolerance lost-step-tolerance))
