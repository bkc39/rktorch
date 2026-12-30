#lang scribble/lp2

@(require (only-in racket/file file->value)
          (only-in racket/format ~a ~r)
          (only-in racket/match match-define)
          (only-in torch/scribblings/epoch-rows percent)
          torch/scribblings/labels
          (for-label torch/data/loader torch/vision/cifar10
                     torch/vision/resnet torch/vision/transforms))

@(define results
   (file->value (collection-file-path "resnet.rktd" "torch" "scribblings" "results")))

@title[#:tag "ex-resnet"]{Training a ResNet classifier on CIFAR-10}

The classic supervised-vision recipe: a ResNet-18 shaped for 32x32 images,
random crops and flips on the device, SGD with momentum and weight decay
under a one-cycle learning-rate schedule, and the forward pass in
@racket[bfloat16] on the GPU. The network lives in
@racketmodname[torch/vision/resnet]; the augmentation in
@racketmodname[torch/vision/transforms]; this program is the trainer around
them, the shape of @secref["ex-mnist"]'s with three more ingredients.

@chunk[<r09-require>
(require torch torch/nn torch/data/loader torch/train
         (only-in torch/vision/cifar10 cifar10-dataset load-cifar10-fixture)
         (only-in torch/vision/resnet ResNet)
         (only-in torch/vision/transforms random-crop random-horizontal-flip))]

@chunk[<r09-provide>
(provide CifarResNet pick-device run-example train-cifar10)]

@bold{The trainer.} Cross-entropy on the logits to train, the
@racket[accuracy] of a test batch to validate; @racket[fit] averages both
over the epoch. @racket[on-after-batch-transfer] runs when a batch reaches the
device, and augments the training batches. The optimizer is SGD with momentum
0.9 and weight decay 5e-4. With @racket[one-cycle?] the momentum is Nesterov's
and @racket[one-cycle-lr] moves the rate, which peaks at @racket[max-lr];
without, the rate stays there. @racket[scheduler-config] steps the schedule
once per batch, and @racket[run-estimated-stepping-batches] is how many steps
the fit will take.

@chunk[<r09-trainer>
(define-trainer (CifarResNet net #:max-lr max-lr #:one-cycle? [one-cycle? #t]
                             #:augment [augment values])
  (define-field net)
  (define-field augment)
  (define-forward (x) (net x))
  (define-optimizers
    (define opt (sgd (parameters net) #:lr max-lr #:momentum 0.9
                     #:nesterov? one-cycle? #:weight-decay 5e-4))
    (cond
      [one-cycle?
       (define steps (run-estimated-stepping-batches run))
       (define schedule (one-cycle-lr opt #:max-lr max-lr #:total-steps steps))
       (values opt (scheduler-config schedule #:interval 'step))]
      [else opt]))
  (define-hook (on-after-batch-transfer xb yb)
    (values (if (eq? (run-stage run) 'train) (augment xb) xb) yb))
  (define-training-step (xb yb)
    (define loss (cross-entropy (net xb) yb))
    (log! 'train/loss loss #:on-epoch? #t)
    loss)
  (define-validation-step (xb yb)
    (log! 'val/acc (accuracy (net xb) yb #:validate-args? #f))))]

@chunk[<r09-device>
(define (pick-device)
  (accelerator-if-available))]

@bold{The deterministic core.} @racket[run-example] is the seeded, offline
entry the test harness and the parity twin drive: a narrow ResNet, base
width 16, and three full-batch steps at a constant rate on the committed
256-image fixture. It answers the per-step losses, the trained classifier and
the device. The rate is a twentieth of the headline run's peak: batch norm
divides by the batch's own statistics, which amplifies the last-bit
differences between two torch builds' kernels, and at the full rate the
two trajectories part after two steps. @racket[#:batch] trains on a prefix
of the fixture, which the tests use to drive every kernel without the full
batch's activations.

@chunk[<r09-run>
(define (run-example #:steps [steps 3] #:batch [batch #f]
                     #:device [device (pick-device)])
  (with-default-device device
    (manual-seed! 0)
    (define-values (xs ys) (load-cifar10-fixture))
    (define n (or batch (length xs)))
    (define fixture (tensor-dataset (narrow xs 0 0 n) (narrow ys 0 0 n)))
    (define classifier
      (CifarResNet (ResNet #:base 16) #:max-lr 0.005 #:one-cycle? #f))
    (define losses '())
    (define (record! _r loss _extra _xb _yb)
      (set! losses (cons (item loss) losses)))
    (fit classifier (dataloader fixture #:batch-size n)
         #:max-epochs steps #:logger #f
         #:callbacks (list (lambda-callback #:on-train-batch-end record!)))
    (values (reverse losses) classifier device)))]

@bold{The headline run.} The full training set, device resident, through the
shuffled loader; every batch cropped with four pixels of padding and flipped at
random on the device, the draws taken from the loader's generator; the
ResNet-18 at its full width; the one-cycle recipe, peaking at the given rate;
autocast on CUDA, and float32 elsewhere. The test set is validated after every
epoch, and the default @racket[stdout-logger] prints the progress.
@racket[train-cifar10] answers the run, whose @racket[run-metric] at
@racket['val/acc] is the last epoch's accuracy.

@chunk[<r09-train>
(define (train-cifar10 #:epochs [epochs 30] #:batch [batch 128]
                       #:max-lr [max-lr 0.1] #:device [device (pick-device)]
                       #:callbacks [callbacks '()] #:ckpt-path [ckpt-path #f])
  (with-default-device device
    (manual-seed! 0)
    (define g (make-generator 0))
    (define (crop-and-flip xb)
      (~> xb (random-crop #:padding 4 #:generator g)
          (random-horizontal-flip #:generator g)))
    (fit (CifarResNet (ResNet) #:max-lr max-lr #:augment crop-and-flip)
         (dataloader (cifar10-dataset 'train #:device device)
                     #:batch-size batch #:shuffle? #t #:generator g)
         #:val (dataloader (cifar10-dataset 'test #:device device)
                           #:batch-size 1000 #:generator (make-generator 0))
         #:max-epochs epochs #:num-sanity-val-steps 0
         #:precision (if (eq? (device-type (default-device)) 'cuda) 'bf16-mixed '32-true)
         #:callbacks callbacks #:ckpt-path ckpt-path)))]

@bold{Stopping and resuming.} A @racket[model-checkpoint] among the callbacks
saves the run after every epoch, and @racket[#:ckpt-path 'last] goes on from
the newest one, as in @secref["ex-fashion-mnist"]. The checkpoint holds
the loader's generator, so the epochs left see the crops and flips they would
have seen.

@racketblock[
(define saver (model-checkpoint #:dirpath "runs/resnet" #:save-last #t))
(train-cifar10 #:callbacks (list saver))
(code:comment "after an interruption")
(train-cifar10 #:callbacks (list saver) #:ckpt-path 'last)]

@bold{The result.} @filepath{scripts/resnet-results.rkt} ran this program at
commit @tt{@(hash-ref results 'commit)} on @(hash-ref results 'hardware)
on @(hash-ref results 'date): @(~a (length (hash-ref results 'epochs)))
epochs in @(~r (hash-ref results 'seconds) #:precision 0) seconds, at
precision @tt{@(hash-ref results 'precision)}. Test accuracy after the last
epoch is @(percent (hash-ref results 'accuracy)) percent.

To run it again, with @envvar{EPOCHS} for another number of epochs:

@commandline[(hash-ref results 'command)]

@(tabular
  #:style 'boxed
  #:sep (hspace 2)
  (cons (list (bold "epoch") (bold "train loss") (bold "test accuracy")
              (bold "seconds"))
        (for/list ([row (in-list (hash-ref results 'epochs))]
                   #:do [(match-define (list epoch loss acc seconds) row)]
                   #:when (or (= 1 epoch) (zero? (modulo epoch 5))))
          (list (~a epoch)
                (~r loss #:precision '(= 4))
                (string-append (percent acc) "%")
                (~r seconds #:precision '(= 1))))))

@chunk[<*>
  <r09-require>
  <r09-provide>
  <r09-trainer>
  <r09-device>
  <r09-run>
  <r09-train>]
