#lang scribble/manual
@(require torch/scribblings/common
          torch/scribblings/labels
          (for-label torch/data/loader))

@title[#:tag "guide-training"]{A training loop}

Everything so far assembles into one small loop. This chapter fits a model
to data end to end, with no dataset machinery in the way --- see
@secref["Datasets_and_loaders"] for those.

@section[#:tag "training-problem"]{Something to learn}

Make inputs, and targets that are a fixed linear function of them. The
model does not know that function; the loop has to find it:

@torch-examples[
(require torch torch/nn)
(manual-seed! 0)
(define xs (randn 64 4))
(define w-true (tensor '((2.0) (-3.0) (0.5) (1.0))))
(define ys (|@| xs w-true))
(shape xs)
(shape ys)
]

@section[#:tag "training-pieces"]{The model and the optimizer}

@torch-examples[
(define-layer (mlp d-in d-hidden d-out)
  (define-field* [fc1 (Linear d-in d-hidden)]
                 [fc2 (Linear d-hidden d-out)])
  (define-forward (x) (~> x fc1 relu fc2)))
(define model (mlp 4 16 1))
(define opt (sgd (parameters model) #:lr 0.05))
]

An @deftech{optimizer} holds the parameters it is responsible for and the
rule for updating them. @racket[sgd] is plain stochastic gradient descent;
@racket[adam] is the adaptive one you will usually reach for on a real
problem.

@section[#:tag "training-step"]{One step}

A step is always the same four moves: measure, clear, differentiate,
update.

@torch-examples[
(define (train-step!)
  (define loss (mse-loss (model xs) ys))
  (zero-grads! opt)
  (backward! loss)
  (step! opt)
  (item loss))
(train-step!)
]

@racket[zero-grads!] is the one that catches people out. Gradients
accumulate, so without clearing them each step you would descend using the
sum of every gradient computed so far; how it clears them is in
@racket[zero-grads!]. Note that it takes the
@emph{optimizer}, not the parameter list.

@section[#:tag "training-loop"]{The loop}

Run the step until the loss stops falling:

@torch-examples[
(for ([i (in-range 30)]) (train-step!))
(train-step!)
]

That is the whole idea. A real loop replaces the fixed batch with an
iteration over a @racket[dataloader], evaluates on held-out data every so
often, and switches the model between @racket[train!] and @racket[eval!]
around those evaluations --- but the four moves in the middle do not
change.

@section[#:tag "training-device"]{Running it on a GPU}

@racket[with-default-device] sets the device every tensor built inside it
is allocated on, the model's parameters and the batch alike, so the same
loop runs on an accelerator without being rewritten:

@racketblock[
(with-default-device (accelerator-if-available)
  (define model (mlp 4 16 1))
  (define opt (sgd (parameters model) #:lr 0.05))
  (code:comment "... the loop, unchanged ...")
  (void))
]

@racket[accelerator-if-available] answers CUDA when it is present, else Metal
when it can allocate, else the CPU.

@section[#:tag "training-trainer"]{Training with a trainer}

A trainer, from @racketmodname[torch/train], is a layer that holds the method:
the model, its optimizer, and what one batch does. @racket[fit] runs the rest
of the loop --- the epochs, the four moves, evaluation and logging:

@torch-examples[
(require torch/data/loader torch/train)
(define-trainer (Regression)
  (define-field net (mlp 4 16 1))
  (define-optimizers (sgd (parameters net) #:lr 0.05))
  (define-training-step (x y)
    (define loss (mse-loss (net x) y))
    (log! 'train/loss loss #:on-epoch? #t)
    loss))
(define r
  (fit (Regression) (dataloader (tensor-dataset xs ys) #:batch-size 16)
       #:max-epochs 3))
(run-metric r 'train/loss)
]

Each part of the loop above has a place in a trainer. The last column is what
PyTorch Lightning calls it:

@tabular[#:sep @hspace[2]
         #:style 'boxed
         (list (list @bold{the loop above} @bold{with a trainer} @bold{Lightning})
               (list @racket[(define model (mlp 4 16 1))]
                     @racket[define-field]
                     @tt{LightningModule.__init__})
               (list @racket[(define opt (sgd ....))]
                     @racket[define-optimizers]
                     @tt{configure_optimizers})
               (list @racket[(mse-loss (model xs) ys)]
                     @racket[define-training-step]
                     @tt{training_step})
               (list @elem{@racket[zero-grads!], @racket[backward!], @racket[step!]}
                     @racket[fit]
                     @tt{Trainer.fit})
               (list @elem{an evaluation between @racket[eval!] and @racket[train!]}
                     @elem{@racket[define-validation-step], @racket[#:val]}
                     @tt{validation_step})
               (list @racket[(item loss)]
                     @elem{@racket[log!], @racket[run-metric]}
                     @elem{@tt{self.log}, @tt{callback_metrics}})
               (list @elem{code between epochs}
                     @elem{@racket[define-hook], @racket[lambda-callback]}
                     @elem{@tt{on_train_epoch_end}, @tt{LambdaCallback}})
               (list @racket[with-default-device]
                     @racket[#:device]
                     @elem{@tt{accelerator}, @tt{devices}}))]

@subsection[#:tag "training-held-out"]{Held-out data and a callback}

@racket[define-validation-step] says what one held-out batch measures, and
@racket[#:val] supplies the batches, once per epoch by default. @racket[fit]
runs them in @racket[eval!] mode with gradients off. A callback runs code at a
hook without being part of the trainer; this one prints both losses as each
epoch ends. The network and its rate are arguments of the trainer now, and
@racket[(define-field net)] makes the network's parameters the trainer's:

@torch-examples[
(define-trainer (Regression net #:lr [lr 0.05])
  (define-field net)
  (define-optimizers (sgd (parameters net) #:lr lr))
  (define-training-step (x y)
    (define loss (mse-loss (net x) y))
    (log! 'train/loss loss #:on-epoch? #t)
    loss)
  (define-validation-step (x y)
    (log! 'val/loss (mse-loss (net x) y))))
(define val-xs (randn 32 4))
(define val-ys (|@| val-xs w-true))
(define report
  (lambda-callback
   #:on-train-epoch-end
   (lambda (r)
     (define (show key) (real->decimal-string (run-metric r key) 3))
     (printf "epoch ~a: train ~a, val ~a\n"
             (run-epoch r) (show 'train/loss) (show 'val/loss)))))
(define held-out
  (fit (Regression (mlp 4 16 1))
       (dataloader (tensor-dataset xs ys) #:batch-size 16 #:shuffle? #t)
       #:val (dataloader (tensor-dataset val-xs val-ys) #:batch-size 16)
       #:max-epochs 5 #:logger #f #:callbacks (list report)))
]

@secref["train-hooks"] lists the hooks, and @secref["train"] the callbacks
that come with the library. @secref["ex-mnist"], @secref["ex-resnet"] and
@secref["ex-diffusion"] train this way on real data.

@subsection[#:tag "training-lightning"]{Coming from Lightning}

What Lightning calls the @tt{Trainer} is @racket[fit] and its keywords; a
trainer here is the @tt{LightningModule}. The hooks run in Lightning's order.
What differs:

@itemlist[
 @item{A step takes the tensors of its batch as separate arguments, and no
       batch index: that is @racket[(run-batch-index run)]. In a step or a
       hook, @racket[run] plays the part of the @tt{Trainer} object.}
 @item{The training step answers the loss, never a dictionary. Anything else
       for @racket[on-train-batch-end] is a second value,
       @racket[(values loss extra)], and @racket[#f] in place of the loss skips
       the batch's backward pass.}
 @item{@racket[fit] trains where the trainer already is, the CPU included.
       Lightning picks an accelerator by itself; here that is
       @racket[#:device (accelerator-if-available)].}
 @item{@racket[fit] saves no checkpoint by itself, where Lightning adds a
       @tt{ModelCheckpoint}. Put a @racket[model-checkpoint] in
       @racket[#:callbacks].}
 @item{There is no progress bar. The default @racket[#:logger] prints rows of
       metrics to the standard output and writes no files;
       @racket[csv-logger] and @racket[jsonl-logger] write them.}
 @item{@racket[fit] has no default length: it needs @racket[#:max-epochs] or
       @racket[#:max-steps].}
 @item{Both run two batches of @racket[#:val] before the first epoch, as a
       check. Lightning then puts the random streams back; @racket[fit] does
       not, so a check that draws, if only through a loader without a
       @racket[#:generator], changes a seeded run.
       @racket[#:num-sanity-val-steps 0] turns it off.}]

@secref["ex-fashion-mnist"] trains one recipe in both.

@subsection[#:tag "training-by-hand"]{When to keep the hand loop}

A trainer earns its place when there are batches, epochs and held-out data to
manage. @secref["ex-style-transfer"] has none of them: it optimizes the pixels
of one image against a frozen network, so it stays a loop. A second optimizer
is no reason to keep one: with @racket[#:automatic-optimization? #f] a
trainer clears, backpropagates and steps by itself and leaves the rest to
@racket[fit], as in @secref["ex-dcgan"].
