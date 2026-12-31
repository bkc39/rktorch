#lang racket/base

(module+ main
  (require (only-in torch/train run-metric)
           torch/scribblings/examples/08-diffusion
           (only-in "private/env.rkt" env-number))
  (printf "device: ~a\n" (pick-device))
  (define run
    (train-cifar10 #:epochs (env-number "EPOCHS" 10) #:out (getenv "OUT")))
  (printf "mean loss ~a\n" (run-metric run 'train/loss)))

(module+ test
  (require (only-in racket/file file->bytes file->value)
           (only-in racket/flonum flsingle)
           (only-in racket/list first last make-list range second third)
           (only-in racket/match match-define)
           (only-in racket/math nan?)
           (only-in racket/port open-output-nowhere)
           (only-in racket/runtime-path #%datum define-runtime-path)
           rackunit
           torch
           torch/data/loader
           torch/nn
           (only-in torch/private/util with-temporary-directory)
           torch/scribblings/examples/08-diffusion
           (only-in torch/tests/private/comparable layer-bytes)
           (only-in torch/train fit lambda-callback run-metric run-trainer)
           torch/vision/diffusion
           (only-in torch/vision/ppm image-grid write-ppm)
           (only-in "private/chapter-on-fixtures.rkt"
                    chapter-on-fixtures training-rows unet-maker)
           (prefix-in fixture: "private/fixture-datasets.rkt")
           (only-in "../../scripts/diffusion-results.rkt" diffusion-record)
           (only-in "../../scripts/run-record.rkt" epoch-recorder))

  (define (hand-loss net sched xs ys #:generator [g #f])
    (define n (length xs))
    (define t
      (~> (rand n #:generator g) (* (schedule-steps sched)) (to-dtype 'int64)))
    (define noise (randn-like xs #:generator g))
    (define y
      (and ys (where (< (rand n #:generator g) 0.1) (full 10 n #:dtype 'int64) ys)))
    (define predicted (net (q-sample sched xs t noise) t y))
    (mse-loss predicted noise))

  (define (hand-step! net sched opt xs [ys #f])
    (zero-grads! opt)
    (define loss (hand-loss net sched xs ys))
    (backward! loss)
    (step! opt)
    (item loss))

  (define (hand-run-example)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define-values (all-xs _ys) (fixture:load-cifar10-fixture))
      (define xs (narrow all-xs 0 0 4))
      (define net (UNet #:base 64 #:mults '(1 2) #:blocks 1 #:attention '(16)
                        #:dropout 0))
      (define sched (linear-schedule))
      (define opt (adam (parameters net) #:lr 1e-3))
      (manual-seed! 0)
      (values (for/list ([_ (in-range 5)])
                (hand-step! net sched opt xs))
              net)))

  (define (weights net)
    (for/list ([p (in-list (parameters net))])
      (~> p detach (to-device 'cpu) (to-dtype 'float64) (* 1.0))))

  (define (decay step)
    (if (zero? step) 0.0 (/ (+ 1.0 step) (+ 10.0 step))))

  (define (averaged average net step)
    (define d (decay step))
    (for/list ([kept (in-list average)] [live (in-list (weights net))])
      (+ (* d kept) (* (- 1.0 d) live))))

  (define (network-of tensors make)
    (define net (make))
    (with-no-grad
      (for ([p (in-list (parameters net))] [t (in-list tensors)])
        (copy! p t)))
    net)

  (define (hand-validation net sched batch)
    (define-values (test-xs test-ys) (fixture:load-cifar10 'test))
    (define-values (total seen)
      (in-eval-mode net
        (with-no-grad
          (for/fold ([total 0.0] [seen 0])
                    ([start (in-range 0 (length test-xs) batch)] [i (in-naturals)])
            (define n (min batch (- (length test-xs) start)))
            (define loss
              (item (hand-loss net sched (narrow test-xs 0 start n)
                               (narrow test-ys 0 start n)
                               #:generator (make-generator i))))
            (values (+ total (* n loss)) (+ seen n))))))
    (/ total seen))

  (struct epoch (losses mean validation state average))

  (define (hand-train-cifar10 #:epochs epochs #:batch batch #:make make)
    (with-default-device 'cpu
      (manual-seed! 0)
      (define loader
        (dataloader (fixture:cifar10-dataset 'train) #:batch-size batch
                    #:shuffle? #t #:generator (make-generator 0)))
      (define net (make))
      (define sched (linear-schedule))
      (define opt (adam (parameters net) #:lr 2e-4))
      (define average (weights net))
      (define step 0)
      (manual-seed! 0)
      (for/list ([_ (in-range epochs)])
        (define-values (losses total seen)
          (for/fold ([losses '()] [total 0.0] [seen 0])
                    ([(xb yb) (in-dataloader loader)])
            (define loss (hand-step! net sched opt xb yb))
            (set! average (averaged average net step))
            (set! step (add1 step))
            (define n (length xb))
            (values (cons loss losses) (~> (* n loss) flsingle (+ total) flsingle) (+ seen n))))
        (define state (rng-state))
        (define validation (hand-validation (network-of average make) sched batch))
        (set-rng-state! state)
        (epoch (reverse losses) (flsingle (/ total seen)) validation
               (layer-bytes net) average))))

  (define (epoch-watcher)
    (define epochs '())
    (define losses '())
    (define state #f)
    (define average #f)
    (define (net-of r) (child-ref (run-trainer r) "net"))
    (define (note-step! r loss _extra _xb _yb)
      (set! losses (cons (item loss) losses))
      (set! state (layer-bytes (net-of r))))
    (define (note-average! r)
      (set! average (weights (net-of r))))
    (define (note-epoch! r)
      (set! epochs
            (cons (epoch (reverse losses) (run-metric r 'train/loss)
                         (run-metric r 'val/loss) state average)
                  epochs))
      (set! losses '()))
    (values (lambda-callback #:on-train-batch-end note-step!
                             #:on-validation-epoch-end note-average!
                             #:on-train-epoch-end note-epoch!)
            (lambda () (reverse epochs))))

  (define (largest-gap tensors expected-tensors)
    (apply max (for/list ([t (in-list tensors)] [expected (in-list expected-tensors)])
                 (~> (- t expected) abs max item))))

  (define (check-is-hand-loop epochs hand-epochs)
    (check-equal? (map epoch-losses epochs) (map epoch-losses hand-epochs))
    (check-equal? (map epoch-mean epochs) (map epoch-mean hand-epochs))
    (check-true (equal? (map epoch-state epochs) (map epoch-state hand-epochs))
                "the weights after each epoch")
    (for ([e (in-list epochs)] [hand (in-list hand-epochs)])
      (check-= (largest-gap (epoch-average e) (epoch-average hand)) 0.0 1e-6
               "the averaged weights")
      (check-= (epoch-validation e) (epoch-validation hand) 1e-5
               "the averaged weights' validation loss")))

  (define train-cifar10-on-fixtures
    (chapter-on-fixtures "08-diffusion" 'train-cifar10))

  (define train-on-fixtures
    (make-keyword-procedure
     (lambda (keywords arguments)
       (parameterize ([current-output-port (open-output-nowhere)])
         (keyword-apply train-cifar10-on-fixtures keywords arguments '())))))

  (define (narrow-unet #:classes [classes 10])
    (UNet #:base 32 #:classes classes))

  (define-layer (pocket-unet #:base [_base 128] #:classes [n 10])
    (define-field* [classes (Embedding (add1 n) 3)]
                   [conv (Conv2d 3 3 3 #:padding 1)]
                   [drop (Dropout #:p 0.1)])
    (define-forward (x t y)
      (define shift
        (~> t (unsqueeze 1) (to-dtype 'float32) (/ 1000.0) (+ (classes y))
            (reshape (length x) 3 1 1)))
      (~> x conv drop (+ shift))))

  (define-values (losses ddpm trained-on) (run-example #:device 'cpu #:batch 4))
  (define net (child-ref ddpm "net"))
  (check-equal? trained-on 'cpu)
  (check-equal? (length losses) 5)

  (test-case "run-example is the hand loop, bit for bit"
    (define-values (hand-losses hand-net) (hand-run-example))
    (check-equal? losses hand-losses)
    (check-true (equal? (layer-bytes net) (layer-bytes hand-net))
                "the trained weights and buffers"))

  (test-case "two epochs of the headline recipe are the hand loop, bit for bit"
    (define hand-epochs
      (hand-train-cifar10 #:epochs 2 #:batch 12 #:make narrow-unet))
    (check-equal? (map (lambda (e) (length (epoch-losses e))) hand-epochs) '(3 3))
    (define-values (watcher epochs) (epoch-watcher))
    (define-values (recorder rows) (epoch-recorder 'train/loss 'val/loss))
    (define run
      (parameterize ([unet-maker narrow-unet])
        (train-on-fixtures #:epochs 2 #:batch 12 #:device 'cpu
                           #:callbacks (list watcher recorder))))
    (check-is-hand-loop (epochs) hand-epochs)
    (check-equal? (map first (rows)) '(1 2))
    (check-equal? (map second (rows)) (map epoch-mean (epochs)))
    (check-equal? (map third (rows)) (map epoch-validation (epochs)))
    (check-equal? (largest-gap (weights (child-ref (run-trainer run) "net"))
                               (epoch-average (last (epochs))))
                  0.0
                  "the trainer keeps the average"))

  (test-case "each epoch's grid is the averaged weights', and leaves training alone"
    (with-temporary-directory (out)
      (define-values (watcher epochs) (epoch-watcher))
      (parameterize ([unet-maker pocket-unet])
        (train-on-fixtures #:epochs 2 #:batch 12 #:out out #:device 'cpu
                           #:callbacks (list watcher)))
      (check-is-hand-loop (epochs)
                          (hand-train-cifar10 #:epochs 2 #:batch 12 #:make pocket-unet))
      (check-equal? (map path->string (directory-list out))
                    '("ddpm-epoch-1.ppm" "ddpm-epoch-2.ppm"))
      (define noise (randn 100 3 32 32 #:generator (make-generator 0)))
      (define classes
        (tensor (for*/list ([_ (in-range 10)] [c (in-range 10)]) c) #:dtype 'int64))
      (for ([e (in-list (epochs))] [i (in-naturals 1)])
        (define file (format "ddpm-epoch-~a.ppm" i))
        (define hand-file (build-path out (string-append "hand-" file)))
        (define samples
          (ddim-sample (network-of (epoch-average e) pocket-unet) (linear-schedule)
                       noise classes #:steps 50))
        (write-ppm hand-file (image-grid samples #:columns 10) #:range '(-1 1))
        (check-true (equal? (file->bytes (build-path out file)) (file->bytes hand-file))
                    file))))

  (test-case "the headline run is ten epochs of 128 at base 128 and rate 2e-4"
    (define networks '())
    (define (noted-unet #:base [base 128] #:classes classes)
      (set! networks (cons (list base classes) networks))
      (pocket-unet #:classes classes))
    (define validated '())
    (define validation-counter
      (lambda-callback #:on-validation-batch-end
                       (lambda (_r _out xb _yb)
                         (set! validated (cons (length xb) validated)))))
    (with-temporary-directory (empty-directory)
      (parameterize ([current-directory empty-directory]
                     [unet-maker noted-unet])
        (define-values (long-watcher long-epochs) (epoch-watcher))
        (define-values (wide-watcher wide-epochs) (epoch-watcher))
        (parameterize ([training-rows 1])
          (train-on-fixtures #:device 'cpu
                             #:callbacks (list long-watcher validation-counter))
          (check-equal? validated (make-list 10 16))
          (check-is-hand-loop
           (long-epochs) (hand-train-cifar10 #:epochs 10 #:batch 128 #:make pocket-unet))
          (set! validated '())
          (train-on-fixtures #:epochs 1 #:batch 1 #:device 'cpu
                             #:callbacks (list validation-counter))
          (check-equal? validated (make-list 8 1)))
        (parameterize ([training-rows 129])
          (train-on-fixtures #:epochs 1 #:device 'cpu #:callbacks (list wide-watcher))
          (check-is-hand-loop
           (wide-epochs) (hand-train-cifar10 #:epochs 1 #:batch 128 #:make pocket-unet)))
        (check-equal? (directory-list) '() "files written unasked")))
    (check-equal? networks '((128 10) (128 10) (128 10))))

  (define-layer (oracle sched image ask)
    (define-forward (x t labels)
      (match-define (and timesteps (cons timestep _)) (tensor->list t))
      (ask timesteps labels)
      (define a (~> sched schedule-alpha-bars (select 0 timestep)))
      (/ (- x (* (sqrt a) image)) (sqrt (- 1.0 a)))))

  (test-case "the sampler recovers the image a perfect predictor knows"
    (with-default-device 'cpu
      (define sched (linear-schedule))
      (define image (tanh (randn 2 3 32 32 #:generator (make-generator 1))))
      (define noise (randn 2 3 32 32 #:generator (make-generator 2)))
      (define classes (tensor '(3 7) #:dtype 'int64))
      (for ([(steps times) (in-hash (hash 1 '(999)
                                          10 (range 999 0 -100)
                                          50 (range 999 0 -20)
                                          (schedule-steps sched) (range 999 -1 -1)))])
        (define asked '())
        (define (note! t labels)
          (check-eq? labels classes)
          (set! asked (cons t asked)))
        (define sampled
          (ddim-sample (oracle sched image note!) sched noise classes #:steps steps))
        (check-equal? (reverse asked) (map (lambda (t) (list t t)) times))
        (check-= (~> (- sampled image) abs max item) 0.0 1e-3
                 (format "~a steps" steps)))))

  (define-layer (squasher)
    (define-forward (x _t _labels) (tanh x)))

  (test-case "the sampler is its formula, computed by hand"
    (define alpha-bars
      (for/fold ([bars '()] [product 1.0] #:result (list->vector (reverse bars)))
                ([i (in-range 1000)])
        (define next (* product (- 1.0 (+ 1e-4 (* (- 0.02 1e-4) (/ i 999.0))))))
        (values (cons next bars) next)))
    (define (hand-sample start)
      (for/fold ([x start])
                ([t (in-list '(999 665 332))] [next (in-list '(665 332 #f))])
        (define a (vector-ref alpha-bars t))
        (define b (if next (vector-ref alpha-bars next) 1.0))
        (define eps (tanh x))
        (define signal (/ (- x (~> (- 1.0 a) sqrt (* eps))) (sqrt a)))
        (define x0 (max -1.0 (min 1.0 signal)))
        (+ (* x0 (sqrt b)) (~> (- 1.0 b) sqrt (* eps)))))
    (define starts '(-2.0 -0.5 -0.01 0.0 0.003 0.3 1.7))
    (define sampled
      (with-default-device 'cpu
        (ddim-sample (squasher) (linear-schedule) (reshape (tensor starts) -1 1 1 1)
                     #f #:steps 3)))
    (check-within (tensor->list sampled) (map hand-sample starts) 1e-4))

  (test-case "the sampler evaluates the network without a graph, and leaves it training"
    (with-default-device 'cpu
      (define net (UNet #:base 32 #:mults '(1) #:blocks 1 #:attention '() #:dropout 0.5))
      (define noise (randn 1 3 32 32))
      (define (sample) (ddim-sample net (linear-schedule) noise #f #:steps 2))
      (define sampled (sample))
      (check-equal? (tensor->list sampled) (tensor->list (sample)) "no dropout")
      (check-false (requires-grad? sampled))
      (check-true (layer-training? net))))

  (test-case "the record is strings and numbers, one row per epoch"
    (define record
      (diffusion-record '((1 0.0712345 0.05 90.12) (2 0.04 0.0312345 80.0))
                        (cpu-device) 171.26 #:commit "0123abcd"))
    (check-equal? (hash-ref record 'epochs)
                  '((1 0.07123 0.05 90.1) (2 0.04 0.03123 80.0)))
    (check-equal? (hash-ref record 'seconds) 171.3)
    (check-equal? (hash-ref record 'command)
                  "EPOCHS=2 nix develop --command racket scripts/diffusion-results.rkt")
    (for ([(key value) (in-hash record)] #:unless (eq? key 'epochs))
      (check-true (or (string? value) (real? value)) (format "~a: ~s" key value))))

  (define-runtime-path results "../../torch/scribblings/results/diffusion.rktd")

  (test-case "the committed record is the headline recipe's, and its validation loss falls"
    (define record (file->value results))
    (define rows (hash-ref record 'epochs))
    (define remade (diffusion-record rows (cuda-device) 1.0 #:commit "0123abcd"))
    (check-equal? (sort (hash-keys record) symbol<?)
                  (sort (hash-keys remade) symbol<?))
    (for ([key (in-list '(model data device command))])
      (check-equal? (hash-ref record key) (hash-ref remade key)))
    (check-false (regexp-match? #rx"-dirty$" (hash-ref record 'commit)))
    (check-equal? (map first rows) (range 1 11))
    (check-true (apply > (map third rows))))

  (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) losses)
              (format "non-finite loss: ~a" losses))
  (check-true (< (last losses) (first losses))
              (format "losses did not decrease: ~a" losses))
  (define names (map car (named-parameters net)))
  (check-equal? (take names 4)
                '("time.fc1.weight" "time.fc1.bias" "time.fc2.weight" "time.fc2.bias"))
  (check-equal? (last names) "out-conv.bias")
  (check-equal? (length names) 144)
  (check-equal? (tensor-shape (car (parameters net))) '(256 64))
  (check-equal? (tensor-shape (net (zeros 2 3 32 32) (tensor '(0 999) #:dtype 'int64) #f))
                '(2 3 32 32))
  (define accel (accelerator-if-available))
  (unless (eq? (device-type accel) 'cpu)
    (test-case "run-example converges on the accelerator, from its own initial weights"
      (define-values (a-losses a-ddpm _a-dev)
        (run-example #:device accel #:batch 4 #:steps 2))
      (check-equal? (device (first (parameters a-ddpm))) accel)
      (check-true (andmap (lambda (l) (and (rational? l) (not (nan? l)))) a-losses)
                  (format "non-finite loss on ~a: ~a" accel a-losses))
      (check-true (< (last a-losses) (first a-losses))
                  (format "~a losses did not decrease: ~a" accel a-losses)))

    (test-case "the headline recipe trains and writes its grid on the accelerator"
      (with-temporary-directory (out)
        (define run
          (parameterize ([unet-maker pocket-unet])
            (train-on-fixtures #:epochs 1 #:batch 12 #:out out #:device accel)))
        (for ([p (in-list (parameters (run-trainer run)))])
          (check-equal? (device p) accel))
        (for ([key (in-list '(train/loss val/loss))])
          (check-pred rational? (run-metric run key) (symbol->string key)))
        (check-equal? (map path->string (directory-list out)) '("ddpm-epoch-1.ppm"))))

    (test-case "a trainer built on the CPU trains and validates on the accelerator"
      (define (epochs-on target)
        (define-values (watcher epochs) (epoch-watcher))
        (with-default-device 'cpu
          (manual-seed! 0)
          (define-values (all-xs all-ys) (fixture:load-cifar10-fixture))
          (define images (tensor-dataset (narrow all-xs 0 0 4) (narrow all-ys 0 0 4)))
          (define (batches)
            (dataloader images #:batch-size 4 #:generator (make-generator 0)))
          (define trainer
            (DDPM (UNet #:base 32 #:mults '(1 2) #:blocks 1 #:dropout 0 #:classes 10)))
          (manual-seed! 0)
          (fit trainer (batches) #:val (batches) #:device target #:max-epochs 3
               #:num-sanity-val-steps 0 #:logger #f #:callbacks (list watcher))
          (for ([p (in-list (parameters trainer))])
            (check-equal? (device-type (device p)) (device-type target))))
        (epochs))
      (define moved (epochs-on accel))
      (check-equal? (length moved) 3)
      (for ([e (in-list moved)] [on-cpu (in-list (epochs-on (cpu-device)))])
        (check-within (epoch-losses e) (epoch-losses on-cpu) 5e-3)
        (check-= (epoch-validation e) (epoch-validation on-cpu) 5e-3)))))
