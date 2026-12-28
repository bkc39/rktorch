#lang scribble/lp2

@(require (only-in racket/file file->value)
          (only-in racket/format ~a)
          (only-in racket/list add-between)
          (only-in racket/match match-define match-lambda)
          (only-in torch/scribblings/common photo)
          torch/scribblings/labels
          (for-label torch/data/loader torch/vision/mnist torch/vision/ppm))

@(define (result name)
   (collection-file-path name "torch" "scribblings" "results"))

@(match-define (hash-table ('commit commit) ('hardware hardware) ('date run-date)
                           ('seconds seconds) ('epochs epoch-rows))
   (file->value (result "dcgan.rktd")))

@title[#:tag "ex-dcgan"]{Training a DCGAN on MNIST}

The first generative example that is not a diffusion model: two networks
in a contest. A generator maps a latent draw to an image through
transposed convolutions; a discriminator scores images as real or fake
through strided convolutions; each trains against the other's current
weights with a binary cross-entropy on the discriminator's logits. The
architecture is the DCGAN paper's shrunk to 28x28: batch norm and ReLU in
the generator, batch norm and leaky ReLU in the discriminator, a hyperbolic
tangent on the output, so the images live in @tt{[-1, 1]}. The two networks
have an optimizer each, so the trainer steps them itself, by manual
optimization.

@chunk[<r10-require>
(require (only-in racket/list first)
         (only-in racket/match match-define)
         (only-in racket/string string-split)
         torch torch/nn torch/data/loader torch/train
         (only-in torch/vision/mnist load-mnist load-mnist-fixture)
         torch/vision/ppm)]

@chunk[<r10-provide>
(provide DCGAN discriminator generator pick-device run-example train-dcgan)]

@bold{The two networks.} The generator lifts a 100-dimensional draw to a
128-channel 7x7 map through a linear layer, then doubles the resolution
twice with transposed convolutions of kernel 4, stride 2 and padding 1;
the discriminator halves it twice with the same kernel shape and reads a
logit off the 128x7x7 map. The generator's first batch norm is one
dimensional, over the flat features, as in the reference code. The three
layers a batch norm follows carry no bias: the normalization subtracts the
mean of each feature or channel, which cancels any constant offset, so a
bias there would have a gradient of exactly zero and train only on
rounding noise.

@chunk[<r10-model>
(define-layer generator (fc bn0 up1 bn1 up2)
  #:init (#:latent [latent 100])
  (set! fc (Linear latent (* 128 7 7) #:bias? #f))
  (set! bn0 (BatchNorm1d (* 128 7 7)))
  (set! up1 (ConvTranspose2d 128 64 4 #:stride 2 #:padding 1 #:bias? #f))
  (set! bn1 (BatchNorm2d 64))
  (set! up2 (ConvTranspose2d 64 1 4 #:stride 2 #:padding 1))
  #:forward (z)
  (~> z fc bn0 relu (reshape (length z) 128 7 7) up1 bn1 relu up2 tanh))

(define-layer discriminator (conv1 conv2 bn fc)
  #:init ()
  (set! conv1 (Conv2d 1 64 4 #:stride 2 #:padding 1))
  (set! conv2 (Conv2d 64 128 4 #:stride 2 #:padding 1 #:bias? #f))
  (set! bn (BatchNorm2d 128))
  (set! fc (Linear (* 128 7 7) 1))
  #:forward (x)
  (~> x conv1 (leaky-relu #:negative-slope 0.2)
      conv2 bn (leaky-relu #:negative-slope 0.2)
      (flatten 1) fc))]

@bold{One step.} With @racket[#:automatic-optimization? #f] the training step
clears, backpropagates and steps, through @racket[manual-zero-grads!],
@racket[manual-backward!] and @racket[manual-step!].
@racket[run-optimizers] answers the optimizers in the order
@racket[define-optimizers] returned them. The discriminator goes first: its
loss is the cross-entropy of the real batch against ones plus that of a
generated batch, detached so the generator does not learn from this half,
against zeros. Then the generator: the same discriminator scores the fresh
batch again, this time with the graph intact, against ones. The latent draw is
made on the CPU whatever device the networks train on, so a seeded run replays
it on the GPU as the twin draws it. Images arrive from the loader in
@tt{[0, 1]} and are rescaled to the generator's range.

@racket[fixed-z] is a hundred latents drawn once, after both networks. Given
@racket[#:on-samples], the trainer calls it at the end of every epoch with the
epoch's number and the images the generator makes of them, so the same hundred
latents can be watched sharpening. The generator draws them in evaluation mode,
where its batch norms use their running statistics.

@chunk[<r10-trainer>
(define-trainer DCGAN (gen disc latent fixed-z on-samples)
  #:automatic-optimization? #f
  (define-init (#:latent [latent 100] #:on-samples [on-samples #f])
    (set! gen (generator #:latent latent))
    (set! disc (discriminator))
    (set! fixed-z (randn 100 latent)))
  (define-optimizers
    (values (adam (parameters gen) #:lr 2e-4 #:beta1 0.5)
            (adam (parameters disc) #:lr 2e-4 #:beta1 0.5)))
  (define-training-step (xb)
    (match-define (list opt-g opt-d) (run-optimizers run))
    (define device (run-device run))
    (define n (length xb))
    (define real (- (* xb 2.0) 1.0))
    (define z (to (randn n latent #:device 'cpu) device))
    (define ones-target (ones n 1 #:device device))
    (define zeros-target (zeros n 1 #:device device))
    (define fake (gen z))
    (manual-zero-grads! run opt-d)
    (define d-loss
      (+ (binary-cross-entropy-with-logits (disc real) ones-target)
         (binary-cross-entropy-with-logits (disc (detach fake)) zeros-target)))
    (manual-backward! run d-loss)
    (manual-step! run opt-d)
    (manual-zero-grads! run opt-g)
    (define g-loss (binary-cross-entropy-with-logits (disc fake) ones-target))
    (manual-backward! run g-loss)
    (manual-step! run opt-g)
    (log! 'train/d d-loss #:on-epoch? #t)
    (log! 'train/g g-loss #:on-epoch? #t)
    (values g-loss d-loss))
  (define-hook (on-train-epoch-end)
    (when on-samples
      (define epoch (add1 (run-epoch run)))
      (on-samples epoch (in-eval-mode gen (with-no-grad (gen fixed-z)))))))]

@chunk[<r10-device>
(define (pick-device)
  (accelerator-if-available))]

@bold{The deterministic core.} @racket[run-example] builds the trainer under
one seed, then reseeds so the latent draws replay on every device, and runs
three full-batch steps on the committed 256-image fixture, one per epoch, with
the paper's Adam settings, a rate of 0.0002 and a first moment of 0.5. It
answers the discriminator and generator losses of each step, the trainer and
the device. The loader has a generator of its own: without one, each pass over
it would draw from the stream the latents come from.

@chunk[<r10-run>
(define (run-example #:steps [steps 3] #:batch [batch #f]
                     #:device [device (pick-device)])
  (with-default-device device
    (manual-seed! 0)
    (define-values (all-xs _ys) (load-mnist-fixture))
    (define xs (if batch (narrow all-xs 0 0 batch) all-xs))
    (define gan (DCGAN))
    (define losses '())
    (define (record! _r g-loss d-loss _xb)
      (set! losses (cons (list (item d-loss) (item g-loss)) losses)))
    (manual-seed! 0)
    (fit gan
         (dataloader (tensor-dataset xs) #:batch-size (length xs)
                     #:generator (make-generator 0))
         #:max-epochs steps #:logger #f
         #:callbacks (list (lambda-callback #:on-train-batch-end record!)))
    (values (reverse losses) gan device)))]

@bold{The headline run.} Shuffled minibatches of the full training set for
a few epochs, the last partial batch dropped because the generator's batch
norm needs more than one image. After each epoch a 10x10 grid of the hundred
fixed latents' images is written as a PPM into @racket[out]; without it nothing
is written. @racket[train-dcgan] answers one row per epoch and the trainer. A
row is the mean discriminator and generator losses and the gradient norm of
each network, generator first, at the epoch's last step. An
@racket[update-monitor] takes the norms: @racket[network-of] makes each network
one block, and the monitor names the two optimizers @tt{Adam} and @tt{Adam-1}
in the order of @racket[define-optimizers].

@chunk[<r10-train>
(define (mnist-images device)
  (with-default-device device
    (define-values (images _labels) (load-mnist 'train))
    images))

(define ((grid-writer out) epoch samples)
  (write-ppm (build-path out (format "dcgan-epoch-~a.ppm" epoch))
             (image-grid samples #:columns 10)
             #:range '(-1 1)))

(define (network-of parameter-name)
  (first (string-split parameter-name ".")))

(define row-keys
  '(train/d train/g grad-norm/Adam/gen grad-norm/Adam-1/disc))

(define (train-dcgan #:epochs [epochs 5] #:batch [batch 128]
                     #:out [out #f] #:device [device (pick-device)]
                     #:train [images (mnist-images device)]
                     #:callbacks [callbacks '()])
  (with-default-device device
    (manual-seed! 0)
    (define loader
      (dataloader (tensor-dataset images)
                  #:batch-size batch #:shuffle? #t #:drop-last? #t
                  #:generator (make-generator 0)))
    (define gan (DCGAN #:on-samples (and out (grid-writer out))))
    (define rows '())
    (define (record! r)
      (define row (for/list ([key (in-list row-keys)]) (run-metric r key)))
      (set! rows (cons row rows)))
    (fit gan loader #:max-epochs epochs #:logger #f
         #:callbacks
         (list* (update-monitor #:block-of network-of
                                #:every-n-steps (dataloader-length loader))
                (lambda-callback #:on-train-epoch-end record!)
                callbacks))
    (values (reverse rows) gan)))]

@bold{The result.} @filepath{scripts/dcgan-results.rkt} ran this program at
commit @tt{@commit} on @hardware on @|run-date|: @(~a (length epoch-rows)) epochs
in @(~a seconds) seconds. The losses do not fall towards zero, since each
network's gain is the other's loss; the images are what improves. The gradient
norms are those of one batch, so they jump from row to row.

@(tabular
  #:style 'boxed
  #:sep (hspace 2)
  (cons (map bold '("epoch" "discriminator loss" "generator loss"
                    "generator gradient" "discriminator gradient"))
        (for/list ([row (in-list epoch-rows)])
          (match-define (cons epoch numbers) row)
          (cons (~a epoch)
                (for/list ([x (in-list numbers)]) (real->decimal-string x 3))))))

The same hundred latents after each epoch, from the first to the last: strokes
at first, and mostly readable digits by the fifth. The images are the
generator's own; none is a picture from MNIST.

@(let ([grid (match-lambda
               [(cons epoch _)
                (photo (result (format "dcgan-epoch-~a.png" epoch)) #:scale 0.7)])])
   (apply para (add-between (map grid epoch-rows) " ")))

@chunk[<*>
  <r10-require>
  <r10-provide>
  <r10-model>
  <r10-trainer>
  <r10-device>
  <r10-run>
  <r10-train>]
