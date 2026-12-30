#lang scribble/lp2

@(require (only-in racket/file file->value)
          (only-in racket/format ~a)
          (only-in racket/list first)
          (only-in racket/match match-define)
          (only-in torch/scribblings/common photo)
          torch/scribblings/labels
          (for-label torch/data/loader torch/vision/mnist torch/vision/ppm))

@(define (result name)
   (collection-file-path name "torch" "scribblings" "results"))

@(match-define (hash-table ('commit commit) ('hardware hardware) ('date run-date)
                           ('seconds seconds) ('epochs epoch-rows)
                           ('command rerun))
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
(require (only-in racket/match match-define)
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
(define-layer (generator #:latent [latent 100])
  (define-field* [fc (Linear latent (* 128 7 7) #:bias? #f)]
                 [bn0 (BatchNorm1d (* 128 7 7))]
                 [up1 (ConvTranspose2d 128 64 4 #:stride 2 #:padding 1 #:bias? #f)]
                 [bn1 (BatchNorm2d 64)]
                 [up2 (ConvTranspose2d 64 1 4 #:stride 2 #:padding 1)])
  (define-forward (z)
    (~> z fc bn0 relu (reshape (length z) 128 7 7) up1 bn1 relu up2 tanh)))

(define-layer (discriminator)
  (define-field* [conv1 (Conv2d 1 64 4 #:stride 2 #:padding 1)]
                 [conv2 (Conv2d 64 128 4 #:stride 2 #:padding 1 #:bias? #f)]
                 [bn (BatchNorm2d 128)]
                 [fc (Linear (* 128 7 7) 1)])
  (define-forward (x)
    (~> x conv1 (leaky-relu #:negative-slope 0.2)
        conv2 bn (leaky-relu #:negative-slope 0.2)
        (flatten 1) fc)))]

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

@chunk[<r10-trainer>
(define (bce logits targets-like)
  (binary-cross-entropy-with-logits logits (targets-like logits)))

(define-trainer DCGAN (gen disc)
  #:automatic-optimization? #f
  (define-init ()
    (set! gen (generator))
    (set! disc (discriminator)))
  (define-optimizers
    (values (adam (parameters gen) #:lr 2e-4 #:beta1 0.5)
            (adam (parameters disc) #:lr 2e-4 #:beta1 0.5)))
  (define-training-step (xb)
    (match-define (list opt-g opt-d) (run-optimizers run))
    (define real (- (* xb 2.0) 1.0))
    (define z (to (randn (length xb) 100 #:device 'cpu) (run-device run)))
    (define fake (gen z))
    (manual-zero-grads! run opt-d)
    (define d-loss
      (+ (~> real disc (bce ones-like)) (~> fake detach disc (bce zeros-like))))
    (manual-backward! run d-loss)
    (manual-step! run opt-d)
    (manual-zero-grads! run opt-g)
    (define g-loss (~> fake disc (bce ones-like)))
    (manual-backward! run g-loss)
    (manual-step! run opt-g)
    (log! 'train/d d-loss #:on-epoch? #t)
    (log! 'train/g g-loss #:on-epoch? #t)
    (values d-loss g-loss)))]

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
    (define (record! _r d-loss g-loss _xb)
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
norm needs more than one image. After each epoch a 10x10 grid of images from
one fixed latent draw is written as a PPM into @racket[out], so the same
hundred latents can be watched sharpening. The generator makes them in
evaluation mode, where its batch norms use their running statistics.
@racket[train-dcgan] answers the mean discriminator and generator losses of
each epoch, and the trainer.

@chunk[<r10-train>
(define (train-dcgan #:epochs [epochs 5] #:batch [batch 128]
                     #:out [out #f] #:device [device (pick-device)]
                     #:callbacks [callbacks '()])
  (with-default-device device
    (manual-seed! 0)
    (define-values (train-x _train-y) (load-mnist 'train))
    (define loader
      (dataloader (tensor-dataset train-x)
                  #:batch-size batch #:shuffle? #t #:drop-last? #t
                  #:generator (make-generator 0)))
    (define gan (DCGAN))
    (define gen (child-ref gan "gen"))
    (define fixed-z (randn 100 100))
    (define rows '())
    (define (finish-epoch! r)
      (set! rows (cons (list (run-metric r 'train/d) (run-metric r 'train/g)) rows))
      (when out
        (define samples (in-eval-mode gen (with-no-grad (gen fixed-z))))
        (define file (format "dcgan-epoch-~a.ppm" (add1 (run-epoch r))))
        (write-ppm (build-path out file)
                   (image-grid samples #:columns 10)
                   #:range '(-1 1))))
    (fit gan loader #:max-epochs epochs #:logger #f
         #:callbacks
         (cons (lambda-callback #:on-train-epoch-end finish-epoch!) callbacks))
    (values (reverse rows) gan)))]

@bold{The result.} @filepath{scripts/dcgan-results.rkt} ran this program at
commit @tt{@commit} on @hardware on @|run-date|: @(~a (length epoch-rows)) epochs
in @(~a seconds) seconds. The losses do not fall towards zero, since each
network's gain is the other's loss; the images are what improves. The script
adds the gradient norm of each network at the epoch's last step, taken by an
@racket[update-monitor]; it is one batch's, so it jumps from row to row.

To run it again, with @envvar{EPOCHS} for another number of epochs:

@commandline[rerun]

@(tabular
  #:style 'boxed
  #:sep (hspace 2)
  (cons (map bold '("epoch" "discriminator loss" "generator loss"
                    "discriminator gradient" "generator gradient"))
        (for/list ([row (in-list epoch-rows)])
          (match-define (cons epoch numbers) row)
          (cons (~a epoch)
                (for/list ([x (in-list numbers)]) (real->decimal-string x 3))))))

The same hundred latents after each epoch, from the first to the last: strokes
at first, and mostly readable digits by the fifth.

@(para
  (for/list ([row (in-list epoch-rows)])
    (define file (format "dcgan-epoch-~a.png" (first row)))
    (list (photo (result file) #:scale 0.7) " ")))

@chunk[<*>
  <r10-require>
  <r10-provide>
  <r10-model>
  <r10-trainer>
  <r10-device>
  <r10-run>
  <r10-train>]
