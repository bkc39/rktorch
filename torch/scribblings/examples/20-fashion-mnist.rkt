#lang scribble/lp2

@(require (only-in racket/file file->value)
          (only-in racket/format ~a)
          (only-in racket/match match-define)
          (only-in scribble/example examples)
          (only-in torch/scribblings/common train-eval)
          (only-in torch/scribblings/epoch-rows epoch-row->strings percent)
          torch/scribblings/labels
          (for-label racket/file torch/data/loader torch/vision/fashion-mnist))

@(match-define (hash-table ('racket ours) ('lightning theirs) ('commit commit)
                           ('hardware hardware) ('date run-date) ('precision precision)
                           ('seed run-seed) ('lightning-version lightning-version)
                           ('python-torch python-torch))
   (file->value (collection-file-path "fashion-mnist.rktd" "torch" "scribblings" "results")))

@title[#:tag "ex-fashion-mnist"]{Fashion-MNIST, step for step with Lightning}

Zalando's Fashion-MNIST is MNIST's shape with harder pictures: shirts, sandals and
bags in place of digits. This chapter trains a small convnet on it with
@racket[fit] and every option a real recipe sets at once: AdamW with the norms and
biases left undecayed, a warmup into a cosine schedule stepped per optimizer step,
gradients accumulated over two batches and clipped, and mixed precision. Its twin,
@filepath{examples/python/20_fashion_mnist.py}, is the same program in Lightning
2.6.5, and the tests hold the two to each other step for step: live where Lightning
is installed, and elsewhere against the twin's trace of the CPU fits, committed beside
the tests. The trace was written on x86_64; other architectures round differently and
are held to it with wider tolerances.

@chunk[<r20-require>
(require (only-in racket/math exact-ceiling)
         torch torch/nn torch/data/loader torch/train)]

@chunk[<r20-provide>
(provide FashionClassifier fashion-net fashion-recipe train-fashion-mnist warmup-steps)]

@bold{The model.} Two convolution blocks, each a 3 by 3 convolution, a batch norm,
a ReLU and a 2 by 2 max pool, take the 28 by 28 picture to 32 channels of 7 by 7,
and two linear layers classify it. There is no dropout, whose draws the twin could
not repeat.

@chunk[<r20-model>
(define-layer conv-block (conv bn pool)
  #:init (in out)
  (set! conv (Conv2d in out 3 #:padding 1))
  (set! bn (BatchNorm2d out))
  (set! pool (MaxPool2d 2))
  #:forward (x)
  (~> x conv bn relu pool))

(define (fashion-net)
  (Sequential (conv-block 1 16) (conv-block 16 32) (Flatten) (Linear 1568 128) relu
              (Linear 128 10)))]

@bold{The trainer.} @racket[weight-decay-param-groups] splits the parameters in
two, the weights that decay and the biases and norms that do not, and
@racket[adamw] takes the groups. The schedule rises linearly from a tenth of the
rate over the first quarter of the optimizer steps and then follows a cosine down;
@racket[run-estimated-stepping-batches] is how many steps the fit will take, as
Lightning's @tt{estimated_stepping_batches}.

@chunk[<r20-trainer>
(define seed 0)
(define lr 2e-3)
(define weight-decay 0.05)
(define accumulate 2)
(define clip-val 0.5)

(define fashion-recipe
  (hasheq 'seed seed 'lr lr 'weight-decay weight-decay 'accumulate accumulate 'clip clip-val))

(define (warmup-steps total)
  (exact-ceiling (/ total 4)))

(define-trainer FashionClassifier (net)
  (define-init () (set! net (fashion-net)))
  (define-forward (x) (net x))
  (define-optimizers
    (define opt (adamw (weight-decay-param-groups net #:weight-decay weight-decay) #:lr lr))
    (define total (run-estimated-stepping-batches run))
    (define warmup (warmup-steps total))
    (values opt
            (scheduler-config
             (sequential-lr opt
                            (list (linear-lr opt #:start-factor 0.1 #:total-iters warmup)
                                  (cosine-annealing-lr opt #:t-max (- total warmup)))
                            #:milestones (list warmup))
             #:interval 'step)))
  (define-training-step (xb yb)
    (define loss (cross-entropy (net xb) yb))
    (log! 'train/loss loss #:on-epoch? #t)
    loss)
  (define-validation-step (xb yb)
    (define logits (net xb))
    (log! 'val/loss (cross-entropy logits yb))
    (log! 'val/acc (~> logits (argmax 1) (eq yb) (to-dtype 'float32) mean))))]

@bold{The fit.} One seeded @racket[fit] over a training and a test
@racket[tensor-dataset]: shuffled training batches from a seeded generator, the test
set after every epoch, two batches accumulated per step, the gradient norm clipped at
@racket[clip-val], at the precision and on the device given. The tests run it on the
committed fixture and the headline on the full sets. It answers the run and the
trained classifier.

@chunk[<r20-fit>
(define (train-fashion-mnist train-set test-set
                             #:batch-size batch-size #:test-batch-size test-batch-size
                             #:epochs epochs #:device device #:precision precision
                             #:log-every-n-steps [log-every 50] #:logger [logger #f]
                             #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (manual-seed! seed)
  (define classifier (FashionClassifier))
  (define run
    (fit classifier
         (dataloader train-set #:batch-size batch-size #:shuffle? #t
                     #:generator (make-generator seed))
         #:val (dataloader test-set #:batch-size test-batch-size)
         #:device device #:precision precision #:max-epochs epochs
         #:accumulate-grad-batches accumulate #:gradient-clip-val clip-val
         #:log-every-n-steps log-every #:logger logger #:callbacks callbacks
         #:ckpt-path ckpt-path))
  (values run classifier))]

@bold{The result.} @filepath{scripts/fashion-mnist-results.rkt} ran this program and
its twin at commit @tt{@commit} on @hardware on @run-date,
@(~a (length (hash-ref ours 'epochs))) epochs at precision @tt{@precision}, seed
@(~a run-seed).
Test accuracy after the last epoch is @(percent (hash-ref ours 'accuracy)) percent
here and @(percent (hash-ref theirs 'accuracy)) percent in Lightning
@lightning-version on PyTorch @|python-torch|.

@(tabular
  #:style 'boxed
  #:sep (hspace 2)
  (cons (list (bold "epoch") (bold "side") (bold "train loss") (bold "test loss")
              (bold "test accuracy") (bold "seconds"))
        (for*/list ([(our-row their-row) (in-parallel (hash-ref ours 'epochs)
                                                      (hash-ref theirs 'epochs))]
                    [(side row) (in-parallel '("Racket" "Lightning") (list our-row their-row))])
          (match-define (cons epoch cells) (epoch-row->strings row))
          (list* epoch side cells))))

@section[#:tag "ex-fashion-mnist-resume"]{Stopping and resuming}

A long fit can stop before its last epoch: the machine restarts, or the job's
time runs out. A checkpoint is a file that holds everything the fit needs to go
on where it stopped: the weights, the optimizer's running averages, the place in
the schedule, the random streams, and the place in the data. A
@racket[model-checkpoint] among the callbacks saves one at the end of every
epoch, and with @racket[#:save-last #t] it also writes @tt{last.ckpt}, a copy of
the newest. Below, the fit trains on the committed fixture, and a callback calls
@racket[request-stop!] after the first epoch, standing in for the interruption.
The listing shows the two files the checkpoint wrote: the first epoch's, named
for its epoch and step, and @tt{last.ckpt}.

@examples[#:eval train-eval #:label #f
(require (only-in racket/file delete-directory/files make-temporary-directory)
         torch/vision/fashion-mnist torch/scribblings/examples/20-fashion-mnist)
(define-values (xs ys) (load-fashion-mnist-fixture 'train))
(define-values (test-xs test-ys) (load-fashion-mnist-fixture 'test))
(define (fixture-fit #:callbacks callbacks #:ckpt-path [ckpt-path #f])
  (define-values (_run classifier)
    (train-fashion-mnist (tensor-dataset xs ys) (tensor-dataset test-xs test-ys)
                         #:batch-size 32 #:test-batch-size 64 #:epochs 2
                         #:device (cpu-device) #:precision '32-true
                         #:callbacks callbacks #:ckpt-path ckpt-path))
  classifier)
(define dir (make-temporary-directory))
(void (fixture-fit #:callbacks (list (lambda-callback #:on-train-epoch-end request-stop!)
                                     (model-checkpoint #:dirpath dir #:save-last #t))))
(map path->string (directory-list dir))
]

To go on, run the same fit with the file as its @racket[#:ckpt-path]. It
restores everything the checkpoint holds and trains the epoch that is left. Give
it the same @racket[#:epochs] as the first time: the schedule is laid out over
the whole fit. The checkpoint also holds the @racket[model-checkpoint]'s own
state, and a fit with no @racket[model-checkpoint] to take it warns that it is
ignored. Here one on the same directory takes it, and with
@racket[#:save-top-k 0] saves nothing more. The resumed weights are, to the bit,
those of a fit that never stopped.

@examples[#:eval train-eval #:label #f
(define resumed
  (fixture-fit #:callbacks (list (model-checkpoint #:dirpath dir #:save-top-k 0))
               #:ckpt-path (build-path dir "last.ckpt")))
(define straight (fixture-fit #:callbacks '()))
(define (weights classifier)
  (map tensor->list (parameters classifier)))
(equal? (weights resumed) (weights straight))
(delete-directory/files dir)
]

Keep the @racket[model-checkpoint] in the resumed fit's callbacks and it goes on
saving, and @racket[#:ckpt-path 'last] then finds the newest @tt{last.ckpt} in
its directory; it warns, as Lightning's does, that the directory already holds
files. The tests resume this fit from checkpoints saved at the end of its first
epoch and partway through each epoch, and check that each ends in the same bits
as the fit that never stopped.

@chunk[<*>
  <r20-require>
  <r20-provide>
  <r20-model>
  <r20-trainer>
  <r20-fit>]
