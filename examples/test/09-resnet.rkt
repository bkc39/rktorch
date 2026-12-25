#lang racket/base

;; Runner + tests for the literate torch/scribblings/examples/09-resnet.rkt.

(require (except-in racket/list argmax flatten take)
         (only-in racket/math nan?)
         torch
         torch/nn
         torch/scribblings/examples/09-resnet
         (only-in torch/foreign/raw/fault with-crossing-hook)
         (only-in torch/vision/cifar10 load-cifar10-fixture))

(module+ main
  (require (only-in "private/env.rkt" env-number))
  ;; The headline run: full CIFAR-10 (downloads + caches the 163 MB archive
  ;; once), test accuracy after every epoch. Pass EPOCHS to override.
  (define epochs (env-number "EPOCHS" 30))
  (printf "device: ~a\n" (pick-device))
  (for ([acc (in-list (train-cifar10 #:epochs epochs))]
        [epoch (in-naturals 1)])
    (printf "epoch ~a: test acc ~a\n" epoch (real->decimal-string acc 4))
    (flush-output)))

(module+ test
  (require (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           torch/data/loader
           (only-in torch/tests/private/comparable host-bytes layer-bytes)
           (only-in torch/vision/resnet ResNet)
           (only-in torch/vision/transforms random-crop random-horizontal-flip)
           (only-in "private/chapter-on-fixtures.rkt"
                    accuracy-judge chapter-on-fixtures resnet-maker
                    training-rows)
           (prefix-in fixture: "private/fixture-datasets.rkt")
           (only-in "private/training-twin.rkt"
                    batch-norm-tolerance check-twin flat-parameters))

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

  (struct evaluation (accuracy logits labels state))

  (define (evaluate net xs ys)
    (evaluation (test-accuracy net xs ys)
                (host-bytes (in-eval-mode net (with-no-grad (net xs))))
                (host-bytes ys)
                (layer-bytes net)))

  (struct epoch (losses evaluation))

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
        (epoch losses (evaluate net test-xs test-ys)))))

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

  (define-values (losses net trained-on) (run-example #:device 'cpu #:batch 8))
  (check-equal? trained-on 'cpu)
  (check-equal? (length losses) 3)

  (test-case "run-example is the hand loop, bit for bit"
    (define-values (hand-losses hand-net) (hand-run-example))
    (check-equal? losses hand-losses)
    (check-true (equal? (layer-bytes net) (layer-bytes hand-net))
                "the trained weights and buffers"))

  (test-case "two epochs of the headline recipe are the hand loop, bit for bit"
    (define epochs (hand-train-cifar10 #:batch 12))
    (check-equal? (map (lambda (e) (length (epoch-losses e))) epochs) '(3 3))
    (check-true (andmap rational? (append-map epoch-losses epochs)))
    (define train-on-fixtures (chapter-on-fixtures "09-resnet" 'train-cifar10))
    (define evaluations
      (parameterize ([accuracy-judge evaluate])
        (train-on-fixtures #:epochs 2 #:batch 12 #:device 'cpu)))
    (define hand-evaluations (map epoch-evaluation epochs))
    (define (check-same part what)
      (check-true (equal? (map part evaluations) (map part hand-evaluations))
                  (format "the ~a after each epoch" what)))
    (check-equal? (map evaluation-accuracy evaluations)
                  (map evaluation-accuracy hand-evaluations))
    (check-same evaluation-logits "validation logits")
    (check-same evaluation-labels "validation labels")
    (check-same evaluation-state "weights and buffers")
    (check-false (check-duplicates (map evaluation-logits hand-evaluations))
                 "an epoch's validation logits tell it from the others"))

  (test-case "the headline run is thirty epochs of 128 at a peak rate of 0.1"
    (define train-on-fixtures (chapter-on-fixtures "09-resnet" 'train-cifar10))
    (parameterize ([accuracy-judge (lambda (net _xs _ys) (layer-bytes net))]
                   [resnet-maker
                    (lambda () (ResNet #:base 1 #:blocks '(1 1 1 1)))]
                   [training-rows 129])
      (define states (train-on-fixtures #:device 'cpu))
      (check-equal? (length states) 30)
      (check-false (check-duplicates states) "every epoch trains")
      (check-true (equal? states
                          (train-on-fixtures #:epochs 30 #:batch 128
                                             #:max-lr 0.1 #:device 'cpu))
                  "the weights and buffers after each epoch")))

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
  (define-values (xs ys) (load-cifar10-fixture))
  (define acc (test-accuracy net xs ys))
  (check-true (<= 0.0 acc 1.0))
  (check-true (layer-training? net) "test-accuracy left the net in eval mode")
  (define hand-acc
    (in-eval-mode net
      (with-no-grad
        (/ (~> (net xs) (argmax 1) (eq ys) sum item) (car (tensor-shape xs))))))
  (check-= acc hand-acc 1e-6 "test-accuracy is the share of argmax hits")
  (define-values (step-loss step-reads)
    (reads-of (lambda ()
                (train-step net (sgd (parameters net) #:lr 0.01)
                            (narrow xs 0 0 8) (narrow ys 0 0 8)))))
  (define-values (control control-reads)
    (reads-of (lambda () (item (tensor 1.0)))))
  (check-true (positive? control-reads) "reads-of sees an item")
  (check-equal? step-reads 0 "train-step reads a value back")
  (check-true (and (tensor? step-loss) (rational? (item step-loss)))
              "train-step hands back the loss")
  ;; Device RNG streams differ from the CPU's for the init, so the on-device
  ;; arm checks convergence, never equality with the CPU losses above.
  (define accel (accelerator-if-available))
  (unless (eq? (device-type accel) 'cpu)
    (define-values (a-losses a-net _a-dev)
      (run-example #:device accel #:batch 8 #:steps 2))
    (check-equal? (device (car (parameters a-net))) accel)
    (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) a-losses)
                (format "non-finite loss on ~a: ~a" accel a-losses))
    (check-true (< (last a-losses) (first a-losses))
                (format "~a losses did not decrease: ~a" accel a-losses)))

  (when (cuda-available?)
    (test-case "the headline recipe trains in bfloat16 on CUDA"
      (define train-on-fixtures (chapter-on-fixtures "09-resnet" 'train-cifar10))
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
