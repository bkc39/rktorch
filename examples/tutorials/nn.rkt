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

(define (fit-from-scratch x-train y-train #:epochs [epochs 2] #:lr [lr 0.5])
  (define weights (requires-grad! (random-weights)))
  (define bias (zeros 10 #:requires-grad? #t))
  (define (model xb) (~> (@ xb weights) (+ bias) log-softmax))
  (for* ([_ (in-range epochs)]
         [start (in-range 0 (length x-train) bs)])
    (define batch (:: start (+ start bs)))
    (define loss (nll (model (ref x-train batch)) (ref y-train batch)))
    (backward! loss)
    (with-no-grad
      (for ([p (in-list (list weights bias))])
        (sub! p (* (grad p) lr))
        (zero! (grad p)))))
  model)

(define-layer (MnistLogisticParameters)
  (define-field* [weights (Parameter (random-weights))]
                 [bias (Parameter (zeros 10))])
  (define-forward (xb) (+ (@ xb weights) bias)))

(define (fit-parameters! model x-train y-train #:epochs [epochs 2] #:lr [lr 0.5])
  (for* ([_ (in-range epochs)]
         [start (in-range 0 (length x-train) bs)])
    (define batch (:: start (+ start bs)))
    (define loss (cross-entropy (model (ref x-train batch)) (ref y-train batch)))
    (backward! loss)
    (with-no-grad
      (for ([p (in-parameters model)])
        (sub! p (* (grad p) lr))
        (zero-grad! p)))))

(define-layer (MnistLogistic)
  (define-field lin (Linear 784 10))
  (define-forward (xb) (lin xb)))

(define (fit-optimizer! model x-train y-train #:epochs [epochs 2] #:lr [lr 0.5])
  (define opt (sgd (parameters model) #:lr lr))
  (for* ([_ (in-range epochs)]
         [start (in-range 0 (length x-train) bs)])
    (define batch (:: start (+ start bs)))
    (define loss (cross-entropy (model (ref x-train batch)) (ref y-train batch)))
    (backward! loss)
    (step! opt)
    (zero-grads! opt)))

(define (get-data train-ds valid-ds #:collate [collate default-collate])
  (values (dataloader train-ds #:batch-size bs #:shuffle? #t #:collate collate)
          (dataloader valid-ds #:batch-size (* bs 2) #:collate collate)))

(define (fit-dataloader! model train-dl valid-dl #:epochs [epochs 2] #:lr [lr 0.5])
  (define opt (sgd (parameters model) #:lr lr))
  (for/last ([_ (in-range epochs)])
    (train! model)
    (for ([(xb yb) (in-dataloader train-dl)])
      (~> (model xb) (cross-entropy yb) backward!)
      (step! opt)
      (zero-grads! opt))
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

(define (cnn-on-flat-rows)
  (Sequential flat->image
              (Conv2d 1 16 3 #:stride 2 #:padding 1) relu
              (Conv2d 16 16 3 #:stride 2 #:padding 1) relu
              (Conv2d 16 10 3 #:stride 2 #:padding 1) relu
              (AvgPool2d 4)
              (Flatten)))

(define (preprocess x y)
  (values (flat->image x) y))

(define (cnn)
  (Sequential (Conv2d 1 16 3 #:stride 2 #:padding 1) relu
              (Conv2d 16 16 3 #:stride 2 #:padding 1) relu
              (Conv2d 16 10 3 #:stride 2 #:padding 1) relu
              (AdaptiveAvgPool2d 1)
              (Flatten)))

(define (results-by-stage x-train y-train x-valid y-valid #:epochs [epochs 2])
  (define (valid-loss model)
    (with-no-grad (~> (model x-valid) (cross-entropy y-valid) item)))
  (define scratch (fit-from-scratch x-train y-train #:epochs epochs))
  (define with-parameters (MnistLogisticParameters))
  (fit-parameters! with-parameters x-train y-train #:epochs epochs)
  (define with-linear (MnistLogistic))
  (fit-optimizer! with-linear x-train y-train #:epochs epochs)
  (define train-ds (tensor-dataset x-train y-train))
  (define valid-ds (tensor-dataset x-valid y-valid))
  (define-values (train-dl valid-dl) (get-data train-ds valid-ds))
  (define-values (train-images valid-images)
    (get-data train-ds valid-ds #:collate (compose preprocess default-collate)))
  (list
   (cons "from scratch, accuracy" (~> (scratch x-valid) (accuracy y-valid) item))
   (cons "from scratch" (valid-loss scratch))
   (cons "nn.Parameter" (valid-loss with-parameters))
   (cons "nn.Linear and optim" (valid-loss with-linear))
   (cons "DataLoader" (fit-dataloader! (MnistLogistic) train-dl valid-dl #:epochs epochs))
   (cons "fit" (fit-classifier! (MnistLogistic) train-dl valid-dl
                                #:epochs epochs #:lr 0.5 #:momentum 0.0))
   (cons "CNN" (fit-classifier! (MnistCNN) train-dl valid-dl #:epochs epochs))
   (cons "nn.Sequential" (fit-classifier! (cnn-on-flat-rows) train-dl valid-dl
                                          #:epochs epochs))
   (cons "wrapped DataLoader" (fit-classifier! (cnn) train-images valid-images
                                               #:epochs epochs))
   (cons "accelerator" (fit-classifier! (cnn) train-images valid-images #:epochs epochs
                                        #:device (accelerator-if-available)))))

(module+ main
  (require (only-in "../test/private/env.rkt" env-number))
  (manual-seed! 0)
  (define-values (images y) (load-mnist 'train))
  (define x (flatten images 1))
  (define stages
    (results-by-stage (ref x (: 50000)) (ref y (: 50000))
                     (ref x (:~ 50000)) (ref y (:~ 50000))
                     #:epochs (env-number "EPOCHS" 2)))
  (for ([stage (in-list stages)])
    (printf "~a: ~a\n" (car stage) (cdr stage))))

(module+ test
  (require rackunit
           (prefix-in library: (only-in torch log-softmax))
           (only-in torch/vision/mnist load-mnist-fixture)
           (only-in "private/twin.rkt" twin-results))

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

  (test-case "the CNNs' outputs are one row of ten classes per image"
    (for ([net (in-list (list (MnistCNN) (cnn-on-flat-rows)))])
      (check-equal? (shape (net x-valid)) '(64 10)))
    (check-equal? (shape ((cnn) (flat->image x-valid))) '(64 10)))

  (define (stages epochs)
    (manual-seed! 0)
    (results-by-stage x-train y-train x-valid y-valid #:epochs epochs))
  (define results (stages 2))

  (test-case "two epochs from seed 0 reach PyTorch's results"
    (for ([(name expected) (in-hash (hash "from scratch, accuracy" 1.0
                                          "from scratch" 0.20856
                                          "nn.Parameter" 0.21637
                                          "nn.Linear and optim" 0.21845
                                          "DataLoader" 0.20274
                                          "fit" 0.20209))])
      (check-within (cdr (assoc name results)) expected 5e-3 name)))

  (test-case "the CNN learns"
    (define-values (train-dl valid-dl)
      (get-data (tensor-dataset x-train y-train) (tensor-dataset x-valid y-valid)
                #:collate (compose preprocess default-collate)))
    (check < (fit-classifier! (cnn) train-dl valid-dl #:epochs 20) (- (log 10) 0.1)))

  (test-case "every stage's result is the twin's"
    (define twin (twin-results "nn"))
    (for ([stage (in-list results)])
      (define name (string->symbol (car stage)))
      (check-within (cdr stage) (hash-ref twin name (cdr stage)) 1e-3 (car stage)))))
