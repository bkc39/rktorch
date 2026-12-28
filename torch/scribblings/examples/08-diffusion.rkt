#lang scribble/lp2

@(require (only-in racket/file file->value)
          (only-in racket/format ~a ~r)
          (only-in racket/match match-define)
          (only-in torch/scribblings/common photo)
          torch/scribblings/labels
          (for-label torch/data/loader torch/vision/cifar10
                     torch/vision/diffusion torch/vision/ppm))

@(define (result name)
   (collection-file-path name "torch" "scribblings" "results"))

@(match-define (hash-table ('commit commit) ('hardware hardware) ('date run-date)
                           ('seconds seconds) ('epochs epoch-rows)
                           ('command rerun))
   (file->value (result "diffusion.rktd")))

@title[#:tag "ex-diffusion"]{Training a denoising diffusion model on CIFAR-10}

The generative-vision capstone: a DDPM in the epsilon-prediction form. A
noising process adds Gaussian noise to a training image over @tt{T} steps;
a UNet learns to predict the noise that was added at a random step;
sampling runs that predictor backwards from pure noise.
Three pieces live in @racketmodname[torch/vision/diffusion]: a
@racket[schedule] of noise levels, the closed-form @racket[q-sample] that jumps
straight to step @tt{t}, and the network. This program is the loss, the
trainer and the sampler around them.

@chunk[<r08-require>
(require torch torch/nn torch/data/loader torch/train
         (only-in torch/vision/cifar10 cifar10-dataset load-cifar10-fixture)
         torch/vision/diffusion torch/vision/ppm)]

@chunk[<r08-provide>
(provide DDPM ddim-sample pick-device run-example train-cifar10)]

@bold{The loss.} Draw a timestep per image uniformly from @tt{[0, T)}, draw
the noise, form @tt{x_t} with @racket[q-sample], and regress the network's
output on that noise with a mean squared error. A class-conditional network
also sees the labels, with a tenth of them replaced by the null label,
the network's class count from @racket[unet-classes], so the same network
learns the unconditional estimate too, which is what classifier-free
guidance needs at sampling time. Every draw is made on the CPU whatever device
the model trains on, the way the PyTorch twin of this example draws them. A
seeded run of a network without dropout, as in @racket[run-example], therefore
replays the same timesteps, noise and dropped labels on the GPU as on the CPU.
Dropout, 0.1 in the default @racket[UNet], draws its masks from the stream of
the model's device, which on the CPU is the stream these draws come from.

@chunk[<r08-loss>
(define (noise-loss net sched xs ys #:generator [g #f])
  (define n (length xs))
  (define classes (unet-classes net))
  (define t
    (~> (rand n #:device 'cpu #:generator g) (* (schedule-steps sched))
        (to-dtype 'int64) (to (device xs))))
  (define noise (~> (randn-like xs #:device 'cpu #:generator g) (to (device xs))))
  (define y
    (and classes
         (where (~> (rand n #:device 'cpu #:generator g) (< 0.1) (to (device xs)))
                (full classes n #:dtype 'int64 #:device (device xs))
                ys)))
  (~> (q-sample sched xs t noise) (net t y) (mse-loss noise)))]

@bold{The trainer.} Adam at a constant rate, and an
@racket[ema-weight-averaging] of the weights: a diffusion model's samples are
better from the average than from the last step's weights. The usual decay of
0.9999 would keep two thirds of the initial weights after ten epochs, so the
decay grows with the step, from 0.18 at the second to 0.998 at the last.
Validation runs with the averaged weights, and draws from a generator seeded by
the batch's index: every epoch is scored on the same timesteps and noise, and
the training draws do not move. The schedule's tables are plain tensors, which
@racket[fit] does not move, so @racket[setup] builds them on the run's device.

@chunk[<r08-trainer>
(define-trainer DDPM (net lr average? sched)
  (define-init (net #:lr [lr 2e-4] #:average? [average? #t])
    (set! sched #f))
  (define-hook (setup _stage)
    (set! sched (with-default-device (run-device run) (linear-schedule))))
  (define-optimizers (adam (parameters net) #:lr lr))
  (define-callbacks
    (define (decay step) (/ (+ 1.0 step) (+ 10.0 step)))
    (if average? (ema-weight-averaging #:decay decay) '()))
  (define-training-step (xs ys)
    (define loss (noise-loss net sched xs ys))
    (log! 'train/loss loss #:on-epoch? #t)
    loss)
  (define-validation-step (xs ys)
    (define g (make-generator (run-batch-index run)))
    (log! 'val/loss (noise-loss net sched xs ys #:generator g))))]

@bold{The sampler.} DDIM, the deterministic one: @racket[steps] timesteps
evenly spaced from the last down, each a forward pass; @racket[steps] is from 1
to the schedule's @racket[schedule-steps]. With @racket[a] the cumulative product
at the current timestep, the image is @tt{sqrt(a) x0 + sqrt(1 - a) eps}, so the
network's estimate of @tt{eps} gives one of @tt{x0}, clamped to the images'
range. @racket[q-sample] mixes the two again at the next timestep; after the last
there is no noise left to mix in, and the estimate of @tt{x0} is the sample.

@chunk[<r08-sample>
(define (ddim-sample net sched noise labels #:steps steps)
  (define total (schedule-steps sched))
  (define times
    (for/list ([i (in-range steps 0 -1)]) (~> (* i total) (quotient steps) sub1)))
  (define (timesteps t)
    (full t (length noise) #:dtype 'int64 #:device (device noise)))
  (in-eval-mode net
    (with-no-grad
      (for/fold ([x noise])
                ([t (in-list times)] [next (in-sequences (cdr times) '(#f))])
        (define eps (net x (timesteps t) labels))
        (define a (select (schedule-alpha-bars sched) 0 t))
        (define signal (- x (~> (- 1.0 a) sqrt (* eps))))
        (define x0 (~> signal (/ (sqrt a)) (clamp #:min -1.0 #:max 1.0)))
        (if next (q-sample sched x0 (timesteps next) eps) x0)))))]

@chunk[<r08-device>
(define (pick-device)
  (accelerator-if-available))]

@bold{The deterministic core.} @racket[run-example] is the seeded, offline
entry the test harness and the parity twin drive: a small unconditional
@racket[UNet], base 64, two levels with attention at 16x16 and no dropout, and
five steps without averaging, each on the whole of the committed 256-image
fixture. It answers the per-step losses, the trainer and the device. The seed is set again
once the model is built, since building it consumes the CPU stream only on a CPU
run, and the loader has a generator of its own: without one, each pass over it
would draw from the stream the noise comes from. @racket[#:batch] trains on the
first images of the fixture instead: the tests take four, which drives every
kernel forward and backward without the gigabytes of activations a full-batch
step holds.

@chunk[<r08-run>
(define (run-example #:steps [steps 5] #:batch [batch 256]
                     #:device [device (pick-device)])
  (with-default-device device
    (manual-seed! 0)
    (define-values (xs ys) (load-cifar10-fixture))
    (define ddpm
      (DDPM (UNet #:base 64 #:mults '(1 2) #:blocks 1 #:attention '(16) #:dropout 0)
            #:lr 0.001 #:average? #f))
    (define losses '())
    (define (record! _r loss _extra _xb _yb)
      (set! losses (cons (item loss) losses)))
    (manual-seed! 0)
    (fit ddpm
         (dataloader (tensor-dataset xs ys) #:batch-size batch
                     #:generator (make-generator 0))
         #:max-epochs steps #:limit-train-batches 1 #:logger #f
         #:callbacks (list (lambda-callback #:on-train-batch-end record!)))
    (values (reverse losses) ddpm device)))]

@bold{The headline run.} The full training set through the shuffled loader,
device resident so a batch is one gather on the GPU, and the class-conditional
DDPM network at the paper's CIFAR-10 size. Eight batches of the test set
validate each epoch. With @racket[#:out], a grid of images sampled from the
averaged weights is written there after each epoch, a column per class, always
from the same noise; it is drawn at the end of validation, since the average
is in the network only then. When the fit ends the trainer keeps the average.
The default @racket[stdout-logger] prints the progress, and
@racket[train-cifar10] answers the run.

@chunk[<r08-train>
(define (train-cifar10 #:epochs [epochs 10] #:batch [batch 128] #:out [out #f]
                       #:device [device (pick-device)] #:callbacks [callbacks '()])
  (with-default-device device
    (manual-seed! 0)
    (define net (UNet #:classes 10))
    (define (draw-grid! r)
      (when out
        (define g (make-generator 0))
        (define noise (to (randn 100 3 32 32 #:device 'cpu #:generator g) device))
        (define labels (tensor (for*/list ([_ 10] [c 10]) c) #:dtype 'int64))
        (define samples (ddim-sample net (linear-schedule) noise labels #:steps 50))
        (define file (format "ddpm-epoch-~a.ppm" (add1 (run-epoch r))))
        (write-ppm (build-path out file)
                   (image-grid samples #:columns 10)
                   #:range '(-1 1))))
    (manual-seed! 0)
    (fit (DDPM net)
         (dataloader (cifar10-dataset 'train #:device device) #:batch-size batch
                     #:shuffle? #t #:generator (make-generator 0))
         #:val (dataloader (cifar10-dataset 'test #:device device)
                           #:batch-size batch #:generator (make-generator 0))
         #:limit-val-batches 8 #:num-sanity-val-steps 0 #:max-epochs epochs
         #:callbacks
         (cons (lambda-callback #:on-validation-epoch-end draw-grid!) callbacks))))]

@bold{The result.} @filepath{scripts/diffusion-results.rkt} ran this program at
commit @tt{@commit} on @hardware on @|run-date|: @(~a (length epoch-rows)) epochs
in @(~r (/ seconds 60) #:precision 0) minutes, the grids and the validation
included. The train loss is the mean over the epoch's steps with the weights of
each step; the validation loss is the averaged weights'.

To run it again, with @envvar{EPOCHS} for another number of epochs:

@commandline[rerun]

@(tabular
  #:style 'boxed
  #:sep (hspace 2)
  (cons (map bold '("epoch" "train loss" "validation loss" "seconds"))
        (for/list ([row (in-list epoch-rows)])
          (match-define (list epoch train-loss val-loss epoch-seconds) row)
          (list (~a epoch)
                (~r train-loss #:precision '(= 4))
                (~r val-loss #:precision '(= 4))
                (~r epoch-seconds #:precision '(= 1))))))

The grid after the last epoch, a column per class in CIFAR-10's order: airplane,
automobile, bird, cat, deer, dog, frog, horse, ship, truck. The colours and
backgrounds are those of photographs, and a few of the horses, deer and
automobiles are recognisable; most of the objects are not. The paper trains
about two hundred times as many steps.

@(photo (result "diffusion-samples.png") #:scale 1)

@chunk[<*>
  <r08-require>
  <r08-provide>
  <r08-loss>
  <r08-trainer>
  <r08-sample>
  <r08-device>
  <r08-run>
  <r08-train>]
