#lang racket/base

(require (except-in torch log-softmax)
         torch/data/loader
         (except-in torch/nn accuracy)
         torch/train
         (only-in torch/vision/mnist load-mnist))

(define bs 64)

(define (log-softmax x)
  (- x (~> x exp (sum -1) log (unsqueeze -1))))

(define (nll input target)
  (~> (ref input (arange (length target)) target) mean -))

(define (accuracy out yb)
  (~> (argmax out 1) (eq yb) (to 'float32) mean))

(define (random-weights)
  (/ (randn 784 10) (sqrt 784)))

(define (batch-slices n)
  (for/list ([start (in-range 0 n bs)])
    (:: start (+ start bs))))

(define (sgd-step! params lr)
  (with-no-grad
    (for ([p (in-list params)])
      (sub! p (* (grad p) lr))
      (zero-grad! p))))

(define (fit-from-scratch x-train y-train #:epochs [epochs 2] #:lr [lr 0.5])
  (define weights (requires-grad! (random-weights)))
  (define bias (zeros 10 #:requires-grad? #t))
  (define (model xb) (~> (@ xb weights) (+ bias) log-softmax))
  (for* ([_ (in-range epochs)] [batch (in-list (batch-slices (length x-train)))])
    (backward! (nll (model (ref x-train batch)) (ref y-train batch)))
    (sgd-step! (list weights bias) lr))
  model)

(define-layer (MnistLogisticParameters)
  (define-field* [weights (Parameter (random-weights))]
                 [bias (Parameter (zeros 10))])
  (define-forward (xb) (+ (@ xb weights) bias)))

(define (fit-parameters! model x-train y-train #:epochs [epochs 2] #:lr [lr 0.5])
  (for* ([_ (in-range epochs)] [batch (in-list (batch-slices (length x-train)))])
    (~> (ref x-train batch) model (cross-entropy (ref y-train batch)) backward!)
    (sgd-step! (parameters model) lr)))

(define-layer (MnistLogistic)
  (define-field lin (Linear 784 10))
  (define-forward (xb) (lin xb)))

(define (descend! opt loss)
  (backward! loss)
  (step! opt)
  (zero-grads! opt))

(define (fit-optimizer! model x-train y-train #:epochs [epochs 2] #:lr [lr 0.5])
  (define opt (sgd (parameters model) #:lr lr))
  (for* ([_ (in-range epochs)] [batch (in-list (batch-slices (length x-train)))])
    (descend! opt (cross-entropy (model (ref x-train batch)) (ref y-train batch)))))

(define (fit-dataset! model train-ds #:epochs [epochs 2] #:lr [lr 0.5])
  (define opt (sgd (parameters model) #:lr lr))
  (for* ([_ (in-range epochs)] [rows (in-list (~> (length train-ds) arange (split bs)))])
    (define-values (xb yb) (dataset-batch train-ds rows default-collate))
    (descend! opt (cross-entropy (model xb) yb))))

(define (fit-dataloader! model train-dl #:epochs [epochs 2] #:lr [lr 0.5])
  (define opt (sgd (parameters model) #:lr lr))
  (for* ([_ (in-range epochs)] [(xb yb) (in-dataloader train-dl)])
    (descend! opt (cross-entropy (model xb) yb))))

(define (get-data train-ds valid-ds #:collate [collate default-collate])
  (values (dataloader train-ds #:batch-size bs #:shuffle? #t #:collate collate)
          (dataloader valid-ds #:batch-size (* bs 2) #:collate collate)))

(define (fit-and-validate! model train-dl valid-dl #:epochs [epochs 2] #:lr [lr 0.5])
  (define opt (sgd (parameters model) #:lr lr))
  (for/last ([_ (in-range epochs)])
    (train! model)
    (for ([(xb yb) (in-dataloader train-dl)])
      (descend! opt (cross-entropy (model xb) yb)))
    (eval! model)
    (with-no-grad
      (/ (for/sum ([(xb yb) (in-dataloader valid-dl)])
           (~> (model xb) (cross-entropy yb) item))
         (length valid-dl)))))

(define-trainer (Classifier model #:lr lr #:momentum momentum)
  (define-field model)
  (define-optimizers (sgd (parameters model) #:lr lr #:momentum momentum))
  (define-training-step (xb yb)
    (cross-entropy (model xb) yb))
  (define-validation-step (xb yb)
    (log! 'val/loss (cross-entropy (model xb) yb))))

(define (fit-classifier! model train-dl valid-dl
                         #:epochs [epochs 2] #:lr [lr 0.1] #:momentum [momentum 0.9]
                         #:device [device #f])
  (define r
    (fit (Classifier model #:lr lr #:momentum momentum) train-dl
         #:val valid-dl #:max-epochs epochs #:device device
         #:logger #f #:num-sanity-val-steps 0))
  (run-metric r 'val/loss))

(define-layer (MnistCNN)
  (define-field* [conv1 (Conv2d 1 16 3 #:stride 2 #:padding 1)]
                 [conv2 (Conv2d 16 16 3 #:stride 2 #:padding 1)]
                 [conv3 (Conv2d 16 10 3 #:stride 2 #:padding 1)])
  (define-forward (xb)
    (~> xb
        (reshape -1 1 28 28)
        conv1 relu
        conv2 relu
        conv3 relu
        (avg-pool2d 4)
        (flatten 1))))

(define (flat->image x)
  (reshape x -1 1 28 28))

(define (convolutions)
  (Sequential (Conv2d 1 16 3 #:stride 2 #:padding 1) relu
              (Conv2d 16 16 3 #:stride 2 #:padding 1) relu
              (Conv2d 16 10 3 #:stride 2 #:padding 1) relu))

(define (cnn-on-flat-rows)
  (Sequential flat->image (convolutions) (AvgPool2d 4) (Flatten)))

(define (preprocess x y)
  (values (flat->image x) y))

(define (cnn)
  (Sequential (convolutions) (AdaptiveAvgPool2d 1) (Flatten)))

(define (results-by-stage x-train y-train x-valid y-valid
                          #:epochs [epochs 2] #:device [device (cpu-device)])
  (define (stage name result)
    (printf "~a: ~a\n" name result)
    (cons name result))
  (define (valid-loss model)
    (with-no-grad (~> (model x-valid) (cross-entropy y-valid) item)))
  (define (loss-after fit! model . data)
    (apply fit! model #:epochs epochs data)
    (valid-loss model))
  (define scratch (fit-from-scratch x-train y-train #:epochs epochs))
  (define train-ds (tensor-dataset x-train y-train))
  (define valid-ds (tensor-dataset x-valid y-valid))
  (define-values (train-dl valid-dl) (get-data train-ds valid-ds))
  (define-values (train-images valid-images)
    (get-data train-ds valid-ds #:collate (compose preprocess default-collate)))
  (define image-cnn (cnn))
  (list
   (stage "from scratch, accuracy" (~> (scratch x-valid) (accuracy y-valid) item))
   (stage "from scratch" (valid-loss scratch))
   (stage "nn.Parameter" (loss-after fit-parameters! (MnistLogisticParameters) x-train y-train))
   (stage "nn.Linear and optim" (loss-after fit-optimizer! (MnistLogistic) x-train y-train))
   (stage "TensorDataset" (loss-after fit-dataset! (MnistLogistic) train-ds))
   (stage "DataLoader"
          (loss-after fit-dataloader! (MnistLogistic) (dataloader train-ds #:batch-size bs)))
   (stage "validation"
          (fit-and-validate! (MnistLogistic) train-dl valid-dl #:epochs epochs))
   (stage "fit" (fit-classifier! (MnistLogistic) train-dl valid-dl
                                 #:epochs epochs #:lr 0.5 #:momentum 0.0))
   (stage "CNN" (fit-classifier! (MnistCNN) train-dl valid-dl #:epochs epochs))
   (stage "nn.Sequential" (fit-classifier! (cnn-on-flat-rows) train-dl valid-dl
                                           #:epochs epochs))
   (stage "wrapped DataLoader" (fit-classifier! image-cnn train-images valid-images
                                                #:epochs epochs))
   (stage "accelerator" (fit-classifier! image-cnn train-images valid-images
                                         #:epochs epochs #:device device))))

(module+ main
  (require (only-in "../test/private/env.rkt" env-count))
  (define epochs (env-count "EPOCHS" 2))
  (manual-seed! 0)
  (define-values (images y) (load-mnist 'train))
  (define x (flatten images 1))
  (void (results-by-stage (ref x (: 50000)) (ref y (: 50000))
                          (ref x (:~ 50000)) (ref y (:~ 50000))
                          #:epochs epochs #:device (accelerator-if-available))))

(module+ test
  (require (only-in racket/dict dict-ref in-dict)
           (only-in racket/port with-output-to-string)
           (only-in racket/string string-contains?)
           rackunit
           (prefix-in library: (only-in torch log-softmax))
           (only-in torch/vision/mnist load-mnist-fixture)
           (only-in "private/twin.rkt" check-twin))

  (define-values (images y) (load-mnist-fixture))
  (define x (flatten images 1))
  (define x-train (ref x (: 192)))
  (define y-train (ref y (: 192)))
  (define x-valid (ref x (:~ 192)))
  (define y-valid (ref y (:~ 192)))

  (test-case "log-softmax and nll by hand are the library's cross-entropy"
    (define logits (randn 64 10))
    (define targets (ref y (: 64)))
    (check-true (allclose (log-softmax logits) (library:log-softmax logits 1) #:atol 1e-6))
    (check-true (allclose (nll (log-softmax logits) targets)
                          (cross-entropy logits targets)
                          #:atol 1e-6)))

  (test-case "accuracy is the share of rows whose largest entry is the target"
    (check-equal? (item (accuracy (eye 4) (tensor '(0 1 2 0)))) 0.75))

  (test-case "Parameters and Linear train alike from the same weights"
    (define by-hand (MnistLogisticParameters))
    (define with-linear (MnistLogistic))
    (with-no-grad
      (for ([p (in-parameters with-linear)] [source (in-parameters by-hand)])
        (copy! p (T source))))
    (fit-parameters! by-hand x-train y-train)
    (fit-optimizer! with-linear x-train y-train)
    (check-true (allclose (by-hand x-valid) (with-linear x-valid) #:atol 1e-4)))

  (test-case "the three CNNs with the same weights agree on one row of classes per image"
    (define by-hand (MnistCNN))
    (define on-flat-rows (cnn-on-flat-rows))
    (define on-images (cnn))
    (with-no-grad
      (for* ([net (in-list (list on-flat-rows on-images))]
             [(p source) (in-parallel (parameters net) (parameters by-hand))])
        (copy! p source)))
    (define logits (by-hand x-valid))
    (check-equal? (shape logits) '(64 10))
    (check-true (allclose (on-flat-rows x-valid) logits #:atol 1e-6))
    (check-true (allclose (on-images (flat->image x-valid)) logits #:atol 1e-6)))

  (define results #f)
  (define printed
    (with-output-to-string
      (lambda ()
        (manual-seed! 0)
        (set! results (results-by-stage x-train y-train x-valid y-valid)))))

  (test-case "each stage reports its result"
    (check-equal? (length (regexp-match* #rx"\n" printed)) (length results))
    (for ([(name _result) (in-dict results)])
      (check-true (string-contains? printed (string-append name ": ")) name)))

  (test-case "two epochs from seed 0 reach PyTorch's results"
    (for ([(name expected) (in-hash (hash "from scratch, accuracy" 1.0
                                          "from scratch" 0.20856
                                          "nn.Parameter" 0.22117
                                          "nn.Linear and optim" 0.20977
                                          "TensorDataset" 0.21162
                                          "DataLoader" 0.21048
                                          "validation" 0.21107
                                          "fit" 0.40306
                                          "CNN" 2.30311
                                          "nn.Sequential" 2.30126
                                          "wrapped DataLoader" 2.30206
                                          "accelerator" 2.30040))])
      (check-within (dict-ref results name) expected 1e-3 name)))

  (test-case "the CNN learns"
    (define-values (train-dl valid-dl)
      (get-data (tensor-dataset x-train y-train) (tensor-dataset x-valid y-valid)
                #:collate (compose preprocess default-collate)))
    (manual-seed! 0)
    (check < (fit-classifier! (cnn) train-dl valid-dl #:epochs 30) 1.8))

  (define (check-result name actual expected)
    (check-within actual expected 1e-3 (symbol->string name)))
  (check-twin "nn"
              (for/hasheq ([(name result) (in-dict results)])
                (values (string->symbol name) result))
              check-result))
