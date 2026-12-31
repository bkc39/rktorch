#lang racket/base

(require (only-in racket/file file->lines make-temporary-file)
         (only-in racket/list rest)
         (only-in racket/match match match-define)
         (only-in racket/string string-split string-trim)
         torch torch/data/loader torch/nn
         (only-in torch/vision/fashion-mnist
                  fashion-mnist-classes fashion-mnist-dataset)
         (only-in torch/vision/image read-image))

(define (initializing-a-tensor)
  (define x-data (tensor '((1 2) (3 4))))
  (values x-data (ones-like x-data) (rand-like x-data #:dtype 'float32)))

(define (attributes-of-a-tensor)
  (define t (rand 3 4))
  (values (shape t) (dtype t) (device t)))

(define (indexing-and-joining)
  (define t (ones 4 4))
  (ref! t : 1 0)
  (values (ref t 0) (ref t : 0) (ref t .. -1) (cat (list t t t) 1)))

(define (arithmetic)
  (define t (ones 4 4))
  (ref! t : 1 0)
  (define matrix-product (@ t (T t)))
  (define elementwise-product (* t t))
  (define total (item (sum t)))
  (add! t 5)
  (values matrix-product elementwise-product total t))

(define (class-name label)
  (list-ref fashion-mnist-classes (item label)))

(define (random-samples dataset count)
  (for/list ([_ (in-range count)])
    (define sample-idx (~> (length dataset) (randint '(1)) item))
    (define-values (img label) (dataset-ref dataset sample-idx))
    (list (class-name label) (squeeze img))))

(define (first-batch dataset)
  (define batches (dataloader dataset #:batch-size 64 #:shuffle? #t))
  (for/first ([(features labels) (in-dataloader batches)])
    (list features labels)))

(define (annotation row)
  (match (map string-trim (string-split row "," #:trim? #f))
    [(list file (app string->number (? exact-integer? label))) (list file label)]
    [_ (raise-user-error 'custom-image-dataset "not a file name and a label: ~s" row)]))

(define-dataset custom-image-dataset (img-labels img-dir transform target-transform)
  #:init (annotations-file img-dir #:transform [transform values]
                                   #:target-transform [target-transform values])
  (set! img-labels (~> (file->lines annotations-file) rest (map annotation _) list->vector))
  #:length (length img-labels)
  #:ref (idx)
  (match-define (list file label) (vector-ref img-labels idx))
  (values (~> (build-path img-dir file) read-image transform)
          (~> label tensor target-transform)))

(define (label->one-hot label)
  (to (one-hot label 10) 'float32))

(define-layer (NeuralNetwork)
  (define-field* [flatten (Flatten)]
                 [linear-relu-stack (Sequential (Linear (* 28 28) 512)
                                                relu
                                                (Linear 512 512)
                                                relu
                                                (Linear 512 10))])
  (define-forward (x) (~> x flatten linear-relu-stack)))

(define (predicted-class model x)
  (~> (model x) (softmax 1) (argmax 1)))

(define (layer-by-layer)
  (define input-image (rand 3 28 28))
  (define flat-image ((Flatten) input-image))
  (define layer1 (Linear (* 28 28) 20))
  (define hidden1 (layer1 flat-image))
  (define activated (relu hidden1))
  (define logits ((Linear 20 10) activated))
  (values flat-image hidden1 activated (softmax logits 1)))

(define (one-layer-gradients)
  (define x (ones 5))
  (define y (zeros 3))
  (define w (randn 5 3 #:requires-grad? #t))
  (define b (randn 3 #:requires-grad? #t))
  (define z (+ (@ x w) b))
  (define loss (binary-cross-entropy-with-logits z y))
  (backward! loss)
  (values z loss w b))

(define (disabling-gradient-tracking)
  (define x (ones 5))
  (define w (randn 5 3 #:requires-grad? #t))
  (define b (randn 3 #:requires-grad? #t))
  (define z (+ (@ x w) b))
  (values (requires-grad? z)
          (requires-grad? (with-no-grad (+ (@ x w) b)))
          (requires-grad? (detach z))))

(define (jacobian-products)
  (define inp (eye 4 5 #:requires-grad? #t))
  (define out (~> (+ inp 1) (pow 2) T))
  (define (call!)
    (backward! out (ones-like out) #:retain-graph? #t)
    (clone (grad inp)))
  (define first-call (call!))
  (define second-call (call!))
  (zero! (grad inp))
  (values first-call second-call (call!)))

(define (train-loop! model optimizer batches size)
  (train! model)
  (for/fold ([seen 0] #:result (void))
            ([(x y) (in-dataloader batches)] [batch (in-naturals)])
    (define loss (cross-entropy (model x) y))
    (backward! loss)
    (step! optimizer)
    (zero-grads! optimizer)
    (define now-seen (+ seen (length y)))
    (when (zero? (remainder batch 100))
      (printf "loss: ~a  [~a/~a]\n" (item loss) now-seen size))
    now-seen))

(define (test-loop model batches size)
  (eval! model)
  (define-values (test-loss correct)
    (with-no-grad
      (for/fold ([test-loss 0.0] [correct 0])
                ([(x y) (in-dataloader batches)])
        (define pred (model x))
        (values (~> (cross-entropy pred y) item (+ test-loss))
                (~> (argmax pred 1) (eq y) sum item (+ correct))))))
  (values (exact->inexact (/ correct size)) (/ test-loss (length batches))))

(define (optimize! model training-data test-data #:epochs epochs)
  (define train-dataloader (dataloader training-data #:batch-size 64))
  (define test-dataloader (dataloader test-data #:batch-size 64))
  (define optimizer (sgd (parameters model) #:lr 1e-3))
  (for/list ([epoch (in-range epochs)])
    (printf "epoch ~a\n" (+ epoch 1))
    (train-loop! model optimizer train-dataloader (length training-data))
    (define-values (accuracy average-loss)
      (test-loop model test-dataloader (length test-data)))
    (printf "test accuracy ~a, average loss ~a\n" accuracy average-loss)
    (list accuracy average-loss)))

(define (saved-and-loaded model [dir (find-system-path 'temp-dir)])
  (define path (make-temporary-file "model~a.safetensors" #:base-dir dir))
  (save-state! model path)
  (define again (NeuralNetwork))
  (load-state! again path)
  (delete-file path)
  (eval! again)
  again)

(module+ main
  (require (only-in "../test/private/env.rkt" env-count))
  (define epochs (env-count "EPOCHS" 10))

  (define (show section . arguments)
    (displayln (object-name section))
    (call-with-values (lambda () (apply section arguments))
                      (lambda results (for-each println results))))

  (with-default-device (accelerator-if-available)
    (manual-seed! 0)
    (define training-data (fashion-mnist-dataset 'train))
    (define test-data (fashion-mnist-dataset 'test))

    (show initializing-a-tensor)
    (show attributes-of-a-tensor)
    (show indexing-and-joining)
    (show arithmetic)

    (for ([sample (in-list (random-samples training-data 9))])
      (match-define (list class img) sample)
      (printf "~a: ~a\n" class (shape img)))
    (match-define (list features labels) (first-batch training-data))
    (printf "a batch of images ~a and labels ~a\n" (shape features) (shape labels))
    (show label->one-hot (ref labels (: 3)))

    (manual-seed! 0)
    (define model (NeuralNetwork))
    (for ([(name p) (in-named-parameters model)])
      (printf "~a: ~a\n" name (shape p)))
    (show predicted-class model (rand 1 28 28))
    (show layer-by-layer)

    (define-values (z loss w b) (one-layer-gradients))
    (printf "z comes from ~a, the loss from ~a\n" (grad-fn z) (grad-fn loss))
    (for-each println (list (grad w) (grad b)))
    (show disabling-gradient-tracking)
    (show jacobian-products)

    (void (optimize! model training-data test-data #:epochs epochs))

    (define loaded (saved-and-loaded model))
    (define-values (x y) (dataset-ref test-data 0))
    (printf "predicted ~s, actual ~s\n"
            (class-name (predicted-class loaded x)) (class-name y))))

(module+ test
  (require (only-in racket/file display-lines-to-file)
           (only-in racket/list first second)
           (only-in racket/port with-output-to-string)
           rackunit
           (only-in torch/private/util with-temporary-directory)
           (only-in torch/vision/fashion-mnist load-fashion-mnist-fixture)
           (only-in "private/twin.rkt" check-twin))

  (define training-data (call-with-values load-fashion-mnist-fixture tensor-dataset))
  (define test-data
    (call-with-values (lambda () (load-fashion-mnist-fixture 'test)) tensor-dataset))

  (define (check-close actual expected [message ""])
    (check-true (allclose actual (tensor expected) #:atol 1e-3) message))

  (test-case "tensors"
    (define-values (_x-data x-ones x-rand) (initializing-a-tensor))
    (check-equal? (list (dtype x-ones) (dtype x-rand)) '(int64 float32))
    (define-values (sizes type _device) (attributes-of-a-tensor))
    (check-equal? (list sizes type) '((3 4) float32))
    (define-values (row column last-column joined) (indexing-and-joining))
    (check-close row '(1.0 0.0 1.0 1.0))
    (check-close column '(1.0 1.0 1.0 1.0))
    (check-close last-column '(1.0 1.0 1.0 1.0))
    (check-equal? (shape joined) '(4 12))
    (define-values (product squares total shifted) (arithmetic))
    (check-true (allclose product (full 3.0 4 4)))
    (check-close (ref squares 0) '(1.0 0.0 1.0 1.0))
    (check-equal? total 12.0)
    (check-close (ref shifted 0) '(6.0 5.0 6.0 6.0)))

  (test-case "datasets and loaders"
    (for ([sample (in-list (random-samples training-data 9))])
      (match-define (list class img) sample)
      (check-not-false (member class fashion-mnist-classes))
      (check-equal? (shape img) '(28 28)))
    (match-define (list features labels) (first-batch training-data))
    (check-equal? (map shape (list features labels)) '((64 1 28 28) (64)))
    (define-values (first-image _label) (dataset-ref training-data 0))
    (manual-seed! 0)
    (match-define (list shuffled _) (first-batch training-data))
    (check-false (equal (ref shuffled 0) first-image)))

  (test-case "a dataset of image files and their annotations"
    (define img-dir (collection-path "torch" "vision" "fixtures" "images"))
    (define (image-dataset . lines)
      (with-temporary-directory (dir)
        (define annotations (build-path dir "labels.csv"))
        (display-lines-to-file lines annotations)
        (custom-image-dataset annotations img-dir
                              #:transform (lambda (image) (/ image 255.0))
                              #:target-transform label->one-hot)))
    (define header "file name, label")
    (define images (image-dataset header "gradient.png, 0" "smooth.jpg, 9"))
    (check-equal? (length images) 2)
    (for ([i (in-naturals)]
          [file (in-list '("gradient.png" "smooth.jpg"))]
          [expected-label (in-list '(0 9))])
      (define-values (image label) (dataset-ref images i))
      (check-true (equal image (/ (read-image (build-path img-dir file)) 255.0)) file)
      (check-equal? (item (argmax label)) expected-label)
      (check-equal? (item (sum label)) 1.0))
    (check-equal? (length (image-dataset header "gradient.png,0")) 1)
    (for ([row (in-list '("gradient.png, zero" "gradient.png" "gradient.png, 0, 1" ""))])
      (check-exn #rx"custom-image-dataset: not a file name and a label"
                 (lambda () (image-dataset header row))
                 row)))

  (test-case "gradients"
    (define-values (first-call second-call after-zeroing) (jacobian-products))
    (define expected
      '((4.0 2.0 2.0 2.0 2.0) (2.0 4.0 2.0 2.0 2.0)
        (2.0 2.0 4.0 2.0 2.0) (2.0 2.0 2.0 4.0 2.0)))
    (check-close first-call expected)
    (check-true (allclose second-call (* first-call 2)))
    (check-close after-zeroing expected)
    (define-values (z loss w b) (one-layer-gradients))
    (check-equal? (map grad-fn (list z loss))
                  '("AddBackward0" "BinaryCrossEntropyWithLogitsBackward0"))
    (check-true (allclose (grad w) (expand (grad b) 5 3)))
    (check-true (allclose (grad b) (/ (sigmoid z) 3)))
    (define-values (tracked untracked detached) (disabling-gradient-tracking))
    (check-equal? (list tracked untracked detached) '(#t #f #f)))

  (manual-seed! 0)
  (define model (NeuralNetwork))
  (define results #f)
  (define printed
    (with-output-to-string
      (lambda () (set! results (optimize! model training-data test-data #:epochs 3)))))

  (test-case "the model"
    (check-equal? (for/list ([(name p) (in-named-parameters model)]) (cons name (shape p)))
                  '(("linear-relu-stack.0.weight" 512 784) ("linear-relu-stack.0.bias" 512)
                    ("linear-relu-stack.2.weight" 512 512) ("linear-relu-stack.2.bias" 512)
                    ("linear-relu-stack.4.weight" 10 512) ("linear-relu-stack.4.bias" 10)))
    (check-equal? (shape (predicted-class model (rand 3 28 28))) '(3))
    (define-values (flat-image hidden1 activated probabilities) (layer-by-layer))
    (check-equal? (map shape (list flat-image hidden1 activated probabilities))
                  '((3 784) (3 20) (3 20) (3 10)))
    (check-true (equal activated (clamp hidden1 #:min 0)))
    (check-true (allclose (sum probabilities 1) (ones 3))))

  (test-case "three epochs lower the loss"
    (check-within (map second results) '(2.30407 2.30286 2.30167) 1e-4)
    (check-within (map first results) '(0.0703 0.0703 0.0781) 0.02)
    (check-equal? (regexp-match* #rx"loss: [0-9.]+  (.*?)\n" printed #:match-select second)
                  '("[64/512]" "[64/512]" "[64/512]")))

  (test-case "a saved and loaded model agrees with the original"
    (define loaded
      (with-temporary-directory (dir)
        (begin0 (saved-and-loaded model dir)
                (check-equal? (directory-list dir) '()))))
    (define-values (x _y) (dataset-ref test-data 0))
    (check-true (equal (model x) (loaded x))))

  (check-twin "basics" (hasheq 'epochs results)
              (lambda (_name actual expected) (check-within actual expected 1e-3))))
