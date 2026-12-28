#lang racket/base

;; Runner + tests for the literate torch/scribblings/examples/09-resnet.rkt.

(module+ main
  (require (only-in torch/train run-metric)
           torch/scribblings/examples/09-resnet
           (only-in "private/env.rkt" env-number))
  (printf "device: ~a\n" (pick-device))
  (define run (train-cifar10 #:epochs (env-number "EPOCHS" 30)))
  (printf "test acc ~a\n" (run-metric run 'val/acc)))

(module+ test
  (require (only-in racket/file file->value)
           (only-in racket/flonum flsingle)
           (only-in racket/list
                    append-map check-duplicates first last range third)
           (only-in racket/match match-define)
           (only-in racket/math nan?)
           (only-in racket/port open-output-nowhere)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           torch
           torch/data/loader
           torch/nn
           torch/scribblings/examples/09-resnet
           (only-in torch/foreign/raw/fault with-crossing-hook)
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/scribblings/examples/05-mnist test-accuracy)
           (only-in torch/tests/private/comparable host-bytes layer-bytes)
           (only-in torch/train
                    fit lambda-callback model-checkpoint request-stop! run-metric)
           (only-in torch/vision/cifar10 load-cifar10-fixture)
           (only-in torch/vision/resnet ResNet)
           (only-in torch/vision/transforms random-crop random-horizontal-flip)
           (only-in "private/chapter-on-fixtures.rkt"
                    chapter-on-fixtures resnet-maker training-rows)
           (prefix-in fixture: "private/fixture-datasets.rkt")
           (only-in "private/training-twin.rkt"
                    batch-norm-tolerance check-twin flat-parameters)
           (only-in "../../scripts/resnet-results.rkt" resnet-record)
           (only-in "../../scripts/run-record.rkt" epoch-recorder))

  (define (hand-step! net opt xs ys)
    (zero-grads! opt)
    (define loss (cross-entropy (net xs) ys))
    (backward! loss)
    (step! opt)
    (item loss))

  (define (hand-run-example)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (all-xs all-ys) (fixture:load-cifar10-fixture))
      (define xs (narrow all-xs 0 0 8))
      (define ys (narrow all-ys 0 0 8))
      (define net (ResNet #:base 16))
      (define opt (sgd (parameters net) #:lr 0.005 #:momentum 0.9
                       #:weight-decay 5e-4))
      (values (for/list ([_ (in-range 3)])
                (hand-step! net opt xs ys))
              net)))

  (struct epoch (losses accuracy logits labels state))

  (define (evaluated losses net xs ys)
    (epoch losses
           (test-accuracy net xs ys)
           (list (host-bytes (in-eval-mode net (with-no-grad (net xs)))))
           (list (host-bytes ys))
           (layer-bytes net)))

  (define (epoch-watcher #:make [make ResNet])
    (define net #f)
    (define losses '())
    (define logits '())
    (define labels '())
    (define epochs '())
    (define (watch! out)
      (unless (requires-grad? out)
        (set! logits (cons (host-bytes out) logits)))
      out)
    (define (make-watched)
      (set! net (make))
      (Sequential net watch!))
    (define (note-loss! _r loss _extra _xb _yb)
      (set! losses (cons (item loss) losses)))
    (define (note-labels! _r _out _xb yb)
      (set! labels (cons (host-bytes yb) labels)))
    (define (note-epoch! r)
      (define this-epoch
        (epoch (reverse losses) (run-metric r 'val/acc) (reverse logits)
               (reverse labels) (layer-bytes net)))
      (set! epochs (cons this-epoch epochs))
      (set! losses '())
      (set! logits '())
      (set! labels '()))
    (values make-watched
            (lambda-callback #:on-train-batch-end note-loss!
                             #:on-validation-batch-end note-labels!
                             #:on-train-epoch-end note-epoch!)
            (lambda () (reverse epochs))))

  (define train-on-fixtures (chapter-on-fixtures "09-resnet" 'train-cifar10))

  (define (hand-train-cifar10 #:batch batch)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define g (make-generator 0))
      (define loader
        (dataloader (fixture:cifar10-dataset 'train) #:batch-size batch
                    #:shuffle? #t #:generator g))
      (define-values (test-xs test-ys) (fixture:load-cifar10 'test))
      (define net (ResNet))
      (define opt (sgd (parameters net) #:lr 0.1 #:momentum 0.9 #:nesterov? #t
                       #:weight-decay 5e-4))
      (define schedule
        (one-cycle-lr opt #:max-lr 0.1
                      #:total-steps (* 2 (dataloader-length loader))))
      (for/list ([_ (in-range 2)])
        (define losses
          (for/list ([(xb yb) (in-dataloader loader)])
            (define augmented
              (~> xb
                  (random-crop #:padding 4 #:generator g)
                  (random-horizontal-flip #:generator g)))
            (begin0 (hand-step! net opt augmented yb)
                    (step! schedule))))
        (evaluated losses net test-xs test-ys))))

  (define (reads-of thunk)
    (define here (current-thread))
    (define reads 0)
    (define (inside-item?)
      (memq 'item
            (map car (continuation-mark-set->context
                      (current-continuation-marks)))))
    (define result
      (with-crossing-hook (lambda ()
                            (when (and (eq? (current-thread) here)
                                       (inside-item?))
                              (set! reads (add1 reads))))
        (thunk)))
    (values result reads))

  (define (float32-mean losses counts)
    (define total
      (for/fold ([total 0.0]) ([loss (in-list losses)] [n (in-list counts)])
        (~> (* n loss) flsingle (+ total) flsingle)))
    (flsingle (/ total (apply + counts))))

  (define-values (losses classifier trained-on)
    (run-example #:device 'cpu #:batch 8))
  (define net (child-ref classifier "net"))
  (check-equal? trained-on 'cpu)
  (check-equal? (length losses) 3)

  (test-case "run-example is the hand loop, bit for bit"
    (define-values (hand-losses hand-net) (hand-run-example))
    (check-equal? losses hand-losses)
    (check-true (equal? (layer-bytes net) (layer-bytes hand-net))
                "the trained weights and buffers"))

  (test-case "two epochs of the headline recipe are the hand loop, bit for bit"
    (define hand-epochs (hand-train-cifar10 #:batch 12))
    (check-equal? (map (lambda (e) (length (epoch-losses e))) hand-epochs) '(3 3))
    (check-true (andmap rational? (append-map epoch-losses hand-epochs)))
    (define-values (make-watched watcher watched) (epoch-watcher))
    (define-values (recorder rows) (epoch-recorder 'train/loss 'val/acc))
    (define run
      (parameterize ([resnet-maker make-watched])
        (train-on-fixtures #:epochs 2 #:batch 12 #:device 'cpu
                           #:callbacks (list watcher recorder))))
    (define epochs (watched))
    (check-equal? (run-metric run 'val/acc) (epoch-accuracy (last hand-epochs)))
    (define (check-same part what)
      (check-true (equal? (map part epochs) (map part hand-epochs))
                  (format "the ~a after each epoch" what)))
    (check-equal? (map epoch-losses epochs) (map epoch-losses hand-epochs))
    (check-equal? (map epoch-accuracy epochs) (map epoch-accuracy hand-epochs))
    (check-same epoch-logits "validation logits")
    (check-same epoch-labels "validation labels")
    (check-same epoch-state "weights and buffers")
    (check-false (check-duplicates (map epoch-logits hand-epochs))
                 "an epoch's validation logits tell it from the others")
    (check-equal? (map first (rows)) '(1 2))
    (for ([row (in-list (rows))] [e (in-list hand-epochs)])
      (match-define (list _ loss accuracy seconds) row)
      (check-equal? loss (float32-mean (epoch-losses e) '(12 12 4))
                    "a row's loss is its epoch's mean over the images")
      (check-equal? accuracy (epoch-accuracy e))
      (check-true (positive? seconds))))

  (define (tiny)
    (ResNet #:base 1 #:blocks '(1 1 1 1)))

  (test-case "an epoch's accuracy is its own"
    (define-values (_xs ys) (fixture:load-cifar10 'test))
    (define labels (tensor->list ys))
    (define (logits-hitting hits)
      (define answers
        (for/list ([label (in-list labels)] [i (in-naturals)])
          (if (< i hits) label (modulo (add1 label) 10))))
      (index-select (eye 10) 0 (tensor answers #:dtype 'int64)))
    (define epoch 0)
    (define (one-hit-more out)
      (cond
        [(requires-grad? out) out]
        [else
         (set! epoch (add1 epoch))
         (logits-hitting epoch)]))
    (define-values (recorder rows) (epoch-recorder 'train/loss 'val/acc))
    (define run
      (parameterize ([resnet-maker (lambda () (Sequential (tiny) one-hit-more))])
        (train-on-fixtures #:epochs 3 #:batch 12 #:device 'cpu
                           #:callbacks (list recorder))))
    (check-equal? (map third (rows)) '(0.0625 0.125 0.1875))
    (check-equal? (run-metric run 'val/acc) 0.1875))

  (test-case "the headline run is thirty epochs of 128 at a peak rate of 0.1"
    (define-values (make-default default-watcher default-epochs)
      (epoch-watcher #:make tiny))
    (define-values (make-explicit explicit-watcher explicit-epochs)
      (epoch-watcher #:make tiny))
    (parameterize ([training-rows 129]
                   [current-output-port (open-output-nowhere)])
      (parameterize ([resnet-maker make-default])
        (train-on-fixtures #:device 'cpu #:callbacks (list default-watcher)))
      (parameterize ([resnet-maker make-explicit])
        (train-on-fixtures #:epochs 30 #:batch 128 #:max-lr 0.1 #:device 'cpu
                           #:callbacks (list explicit-watcher))))
    (define states (map epoch-state (default-epochs)))
    (check-equal? (length states) 30)
    (check-false (check-duplicates states) "every epoch trains")
    (check-true (equal? states (map epoch-state (explicit-epochs)))
                "the weights and buffers after each epoch"))

  (test-case "only training batches are augmented"
    (with-default-device 'cpu
      (define augmented 0)
      (define (count! xb)
        (set! augmented (add1 augmented))
        xb)
      (define-values (xs ys) (load-cifar10-fixture))
      (define batches
        (dataloader (tensor-dataset (narrow xs 0 0 8) (narrow ys 0 0 8))
                    #:batch-size 4 #:generator (make-generator 0)))
      (define classifier
        (CifarResNet (tiny) #:max-lr 0.01 #:one-cycle? #f #:augment count!))
      (void (fit classifier batches #:val batches #:max-epochs 2 #:logger #f))
      (check-equal? augmented 4)))

  (test-case "a run resumed after its first epoch is the run that never stopped"
    (with-temporary-directory (dir)
      (define saver (model-checkpoint #:dirpath dir #:save-last #t))
      (define stop (lambda-callback #:on-train-epoch-end request-stop!))
      (define-values (make-straight straight-watcher straight)
        (epoch-watcher #:make tiny))
      (define-values (make-stopped stopped-watcher stopped)
        (epoch-watcher #:make tiny))
      (define-values (make-resumed resumed-watcher resumed)
        (epoch-watcher #:make tiny))
      (parameterize ([resnet-maker make-straight])
        (train-on-fixtures #:epochs 2 #:batch 12 #:device 'cpu
                           #:callbacks (list straight-watcher)))
      (parameterize ([resnet-maker make-stopped])
        (train-on-fixtures #:epochs 2 #:batch 12 #:device 'cpu
                           #:callbacks (list stopped-watcher saver stop)))
      (parameterize ([resnet-maker make-resumed]
                     [current-error-port (open-output-nowhere)])
        (train-on-fixtures #:epochs 2 #:batch 12 #:device 'cpu
                           #:callbacks (list resumed-watcher saver)
                           #:ckpt-path 'last))
      (check-equal? (map length (list (stopped) (resumed))) '(1 1))
      (for ([part (list epoch-losses epoch-accuracy epoch-logits epoch-state)])
        (check-true (equal? (map part (append (stopped) (resumed)))
                            (map part (straight)))
                    (format "~a" (object-name part))))))

  (test-case "no training step reads a value back"
    (define (reads-over images)
      (define-values (_answer reads)
        (parameterize ([resnet-maker tiny] [training-rows images])
          (reads-of (lambda ()
                      (train-on-fixtures #:epochs 1 #:batch 6 #:device 'cpu)))))
      reads)
    (define-values (_control control-reads)
      (reads-of (lambda () (item (tensor 1.0)))))
    (check-true (positive? control-reads) "reads-of sees an item")
    (check-equal? (reads-over 36) (reads-over 12)))

  (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) losses)
              (format "non-finite loss: ~a" losses))
  (check-true (< (last losses) (first losses))
              (format "losses did not decrease: ~a" losses))
  (define names (map car (named-parameters net)))
  (check-equal? (take names 3) '("stem.weight" "bn.weight" "bn.bias"))
  (check-equal? (list-ref names 3) "layer1.0.conv1.weight")
  (check-equal? (last names) "fc.bias")
  ;; the stem and its norm, four stages of two blocks with six tensors
  ;; each and nine where the first block projects, then the head
  (check-equal? (length names) (+ 3 (* 2 6) (* 3 (+ 9 6)) 2))
  (check-equal? (tensor-shape (car (parameters net))) '(16 3 3 3))
  (check-not-false (member "layer2.0.shortcut.0.weight" names) "the projection")
  (check-false (member "layer1.0.shortcut.0.weight" names) "identity elsewhere")
  (check-equal? (tensor-shape (net (zeros 2 3 32 32))) '(2 10))
  (check-true (layer-training? net))

  (define-runtime-path results "../../torch/scribblings/results/resnet.rktd")

  (test-case "the committed record is the headline recipe's, at its accuracy"
    (define record (file->value results))
    (define rows (hash-ref record 'epochs))
    (define remade
      (resnet-record rows (cpu-device) 1.0 #:commit "0123abcd" #:precision '32-true))
    (check-equal? (sort (hash-keys record) symbol<?)
                  (sort (hash-keys remade) symbol<?))
    (check-equal? (map first rows) (range 1 31))
    (check-equal? (hash-ref record 'precision) "bf16-mixed")
    (check-equal? (hash-ref record 'accuracy) (third (last rows)))
    (check-true (>= (hash-ref record 'accuracy) 0.93)))

  (test-case "a CUDA run is recorded on a host without nvidia-smi"
    (parameterize ([current-environment-variables (make-environment-variables)])
      (define record
        (resnet-record '((1 2.0 0.5 3.0) (2 1.5 0.61234 3.0)) (cuda-device) 6.04
                       #:commit "0123abcd" #:precision 'bf16-mixed))
      (check-equal? (hash-ref record 'hardware) "cuda")
      (check-equal? (hash-ref record 'accuracy) 0.6123)
      (check-equal? (hash-ref record 'seconds) 6.0)
      (check-equal? (hash-ref record 'command)
                    "EPOCHS=2 nix develop .#cuda --command racket scripts/resnet-results.rkt")))

  ;; Device RNG streams differ from the CPU's for the init, so the on-device
  ;; arm checks convergence, never equality with the CPU losses above.
  (define accel (accelerator-if-available))
  (unless (eq? (device-type accel) 'cpu)
    (define-values (a-losses a-classifier _a-dev)
      (run-example #:device accel #:batch 8 #:steps 2))
    (check-equal? (device (first (parameters a-classifier))) accel)
    (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) a-losses)
                (format "non-finite loss on ~a: ~a" accel a-losses))
    (check-true (< (last a-losses) (first a-losses))
                (format "~a losses did not decrease: ~a" accel a-losses)))

  (when (cuda-available?)
    (test-case "the headline recipe trains in bfloat16 on CUDA"
      (define dtypes '())
      (define (observe logits)
        (when (requires-grad? logits)
          (set! dtypes (cons (dtype logits) dtypes)))
        logits)
      (parameterize ([resnet-maker
                      (lambda () (Sequential (ResNet #:base 16) observe))])
        (train-on-fixtures #:epochs 1 #:batch 12 #:device 'cuda))
      (check-equal? dtypes '(bfloat16 bfloat16 bfloat16))))

  (define-runtime-path resnet-twin "../python/09_resnet.py")
  (define (train-on device)
    (define-values (twin-losses trained _device) (run-example #:device device))
    (values twin-losses (flat-parameters trained)))
  (check-twin "09_resnet" resnet-twin train-on #:tolerance batch-norm-tolerance))
