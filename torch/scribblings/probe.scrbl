#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels
          (for-label (only-in torch/data/loader dataset? tensor-dataset)))

@title[#:tag "probes"]{Probes}

@defmodule[torch/train #:link-target? #f]

How well a frozen encoder's features separate the classes: a linear
classifier and a k-nearest-neighbour vote over cached features.
Standardisation statistics come from the fit split only; a probe's weight
decay is chosen on the select split; and the test split should be scored
once.

@defproc[(probe-dataset [encoder (or/c layer? procedure?)]
                        [dataset dataset?]
                        [#:pool pool probe-pool/c 'cls]
                        [#:forward forward (or/c #f (procedure-arity-includes/c 1)) #f]
                        [#:batch-size batch-size exact-positive-integer? 1024]
                        [#:device device (or/c #f device/c) #f]
                        [#:classes classes (or/c #f exact-positive-integer?) #f])
         probe-dataset?]{
One pass of @racket[encoder] over @racket[dataset] in @racket['eval] mode
under @racket[with-no-grad], in batches of @racket[batch-size]. It keeps
float32 features and @racket['int64] labels on @racket[device] as a dataset
of @racket[(features label)] items. Each batch's first two values are
images and labels; @racket[forward] takes the images to the encoder's
output, by default @racket[(encoder images)]. @racket[pool] reduces tokens
@tt{[N, T, D]}: @racket['cls] is token 0, @racket['mean] is the mean of the
others, @racket['cls+mean] concatenates the two, and @racket[#f] keeps a
@tt{[N, D]} output as it is. Every layer's mode is restored afterwards.
Images go to the encoder's device: its first parameter's, else the
dataset's, else @racket[(default-device)]; @racket[device] defaults to it.
An empty dataset, or a label outside @tt{[0, classes)}, raises
@racket[exn:fail:contract?].

@examples[#:eval train-eval
(define images (tensor-dataset (randn 32 1 2 2) (tensor (for/list ([i 32]) (modulo i 4)))))
(define encoded (probe-dataset (Sequential (Flatten) (Linear 4 8)) images #:pool #f))
(shape (probe-dataset-features encoded))]
}

@defproc[(tensors->probe-dataset [features tensor?]
                                 [labels tensor?]
                                 [#:classes classes (or/c #f exact-positive-integer?) #f])
         probe-dataset?]{
Features already computed, @tt{[N, D]} @racket['float32] or
@racket['float64], with their @tt{[N]} @racket['int64] labels: at least
one row, labels in @tt{[0, classes)}, features and labels on one device.
The features are kept detached.
}

@deftogether[(@defproc[(probe-dataset-features [ds probe-dataset?]) tensor?]
              @defproc[(probe-dataset-labels [ds probe-dataset?]) tensor?]
              @defproc[(probe-dataset-classes [ds probe-dataset?]) exact-positive-integer?]
              @defproc[(probe-dataset-indices [ds probe-dataset?]) (or/c #f tensor?)]
              @defproc[(probe-dataset? [v any/c]) boolean?])]{
The cached tensors; the class count (1 + the largest label unless given);
and the rows of the dataset a split came from, or @racket[#f].
}

@defthing[probe-pool/c flat-contract?]{
Holds for @racket['cls], @racket['mean], @racket['cls+mean] and
@racket[#f].
}

@defproc[(probe-split [ds probe-dataset?]
                      [#:select-per-class per-class exact-positive-integer? 500]
                      [#:seed seed seed/c 0])
         (values probe-dataset? probe-dataset?)]{
A stratified held-out split, the fit split first:
@racket[per-class] rows of each class drawn with a generator seeded
@racket[seed] as the select split, and the rest as the fit split, both in
ascending order. It depends only on the labels and the seed, so features
of the same images split the same way. The defaults give CIFAR-10's
45,000 / 5,000. A class with fewer than @racket[per-class] rows raises
@racket[exn:fail:contract?].
}

@defproc[(linear-probe [fit probe-dataset?]
                       [select (or/c #f probe-dataset?) #f]
                       [#:weight-decays weight-decays (non-empty-listof (>=/c 0))
                                        '(1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1)]
                       [#:weight-decay weight-decay (or/c #f (>=/c 0)) #f]
                       [#:max-iter max-iter exact-positive-integer? 1000])
         linear-probe?]{
Multinomial logistic regression on the fit split's standardised features,
fitted full batch by L-BFGS with strong-Wolfe line search from zero
weights. The objective is mean cross-entropy plus half the weight decay
times the squared weights; the bias is not decayed. With @racket[select],
it fits once per entry of @racket[weight-decays] and keeps the first with
the best select accuracy; its classes must be within the fit's. Otherwise
it fits once at @racket[weight-decay].

@examples[#:eval train-eval
(manual-seed! 0)
(define blobs
  (tensors->probe-dataset (cat (list (+ (randn 60 2) 3.0) (- (randn 60 2) 3.0)))
                          (cat (list (zeros 60 #:dtype 'int64) (ones 60 #:dtype 'int64)))))
(define-values (fit-set select-set) (probe-split blobs #:select-per-class 10))
(define probe (linear-probe fit-set select-set))
(linear-probe-weight-decay probe)
(probe-accuracy probe select-set)]
}

@deftogether[(@defproc[(linear-probe-weight [p linear-probe?]) tensor?]
              @defproc[(linear-probe-bias [p linear-probe?]) tensor?]
              @defproc[(linear-probe-weight-decay [p linear-probe?]) (>=/c 0)]
              @defproc[(linear-probe-sweep [p linear-probe?])
                       (or/c #f (listof (cons/c (>=/c 0) (real-in 0 1))))]
              @defproc[(linear-probe-mean [p linear-probe?]) tensor?]
              @defproc[(linear-probe-std [p linear-probe?]) tensor?]
              @defproc[(linear-probe-classes [p linear-probe?]) exact-positive-integer?]
              @defproc[(linear-probe? [v any/c]) boolean?])]{
@tt{[D, C]} weights applied as @racket[x W + b]. The sweep is each weight
decay with its select accuracy, or @racket[#f]. The mean and std are the
standardiser's.
}

@defproc[(probe-accuracy [probe linear-probe?] [ds probe-dataset?]) (real-in 0 1)]{
The probe's top-1 accuracy on @racket[ds], standardised with the probe's
own statistics.
}

@defproc[(knn-accuracy [fit probe-dataset?]
                       [query (or/c #f probe-dataset?) #f]
                       [#:k k exact-positive-integer? 20]
                       [#:temperature temperature (>/c 0) 0.07]
                       [#:standardize? standardize? boolean? #t]
                       [#:batch-size batch-size exact-positive-integer? 1000])
         (real-in 0 1)]{
Top-1 accuracy of a weighted vote among the @racket[k] fit rows most
cosine-similar to each query row, after standardising both with the fit's
statistics when @racket[standardize?], which needs at least two fit rows.
Each neighbour votes @racket[(exp (/ similarity temperature))], scaled
per query row by its nearest neighbour's vote so that a small
@racket[temperature] does not overflow. Without @racket[query] it scores
the fit split, each row leaving itself out.

@examples[#:eval train-eval
(knn-accuracy fit-set)
(knn-accuracy fit-set select-set)]
}

@section[#:tag "probe-evaluator"]{Probing during a fit}

@defproc[(probe-evaluator [dataset dataset?]
                          [#:forward forward (or/c #f (procedure-arity-includes/c 2)) #f]
                          [#:pool pool probe-pool/c 'cls]
                          [#:batch-size batch-size exact-positive-integer? 1024]
                          [#:classes classes (or/c #f exact-positive-integer?) #f]
                          [#:select-per-class per-class exact-positive-integer? 500]
                          [#:split-seed split-seed seed/c 0]
                          [#:weight-decays weight-decays (non-empty-listof (>=/c 0))
                                           '(1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1)]
                          [#:max-iter max-iter exact-positive-integer? 1000]
                          [#:k k exact-positive-integer? 20]
                          [#:temperature temperature (>/c 0) 0.07]
                          [#:every-n-epochs n exact-positive-integer? 1]
                          [#:floors floors probe-floors/c '(random-init pixels)]
                          [#:name name symbol? 'probe])
         callback?]{
A callback that probes the trainer's features on the labelled training set
@racket[dataset], split by @racket[probe-split], at the end of every
@racket[n]th epoch and of the last. @racket[forward] takes the trainer and a
batch of images to the encoder's output, by default @racket[(trainer images)].
It runs in @racket['eval] mode at the fit's precision, and any normalisation
belongs in it. A probe leaves the fit's parameters, gradients, modes and
random streams as they were.

Under the prefix @racket[name] it logs @tt{train-acc} and @tt{val-acc} of
@racket[linear-probe], @tt{knn-train-acc} and @tt{knn-val-acc} of
@racket[knn-accuracy], and the probe's @tt{weight-decay}: @tt{probe/val-acc}
and so on. @tt{val} is the select split, which also chose the weight
decay.

Each of @racket[floors] is measured once, before the first step:
@racket['random-init] is the trainer as the fit found it and
@racket['pixels] the flattened images. Its four accuracies are logged as
@tt{probe/pixels/val-acc}, and each probe logs the gap of its two @tt{val}
accuracies to it as @tt{probe/val-acc-over-pixels}. Checkpoints carry the
floors, and a resumed fit compares with the saved ones even when @racket[k],
@racket[pool], @racket[forward] or @racket[dataset] has changed. A fit
resumed past step 0 from a checkpoint without @racket['random-init] warns and
leaves out that floor and its gaps; it still measures @racket['pixels].

When a later callback or the trainer's own hook stops the fit in its
@tt{on-train-epoch-end}, that epoch is probed only if it is an @racket[n]th
one. @racket[early-stopping] with @racket[#:check-on-train-epoch-end]
@racket[#f] stops the fit before the probe instead.

To keep the best probe, give @racket[model-checkpoint] the same
@racket[#:every-n-epochs]: at other epochs it reads the previous probe's
value. When the number of epochs is not a multiple of @racket[n], the last
one is probed but not saved. Pass @racket[#:save-on-train-epoch-end #t] unless
validation runs once per epoch, since a save at the end of validation comes
before that epoch's probe.

@examples[#:eval train-eval
(define-trainer Labeller (encoder head)
  (define-init ()
    (set! encoder (Sequential (Flatten) (Linear 4 8)))
    (set! head (Linear 8 4)))
  (define-optimizers (sgd (append (parameters encoder) (parameters head)) #:lr 0.1))
  (define-training-step (x y) (~> (encoder x) head (cross-entropy y))))
(define probed
  (fit (Labeller) (dataloader images #:batch-size 8) #:max-epochs 2 #:logger #f
       #:callbacks (list (probe-evaluator images
                                          #:forward (lambda (tr x) ((child-ref tr "encoder") x))
                                          #:pool #f #:select-per-class 2 #:k 4))))
(run-metric probed 'probe/val-acc)
(run-metric probed 'probe/val-acc-over-random-init)]
}

@defproc[(probe-evaluator? [v any/c]) boolean?]{
Recognizes the callback.
}

@defthing[probe-floors/c flat-contract?]{
A list of @racket['random-init] and @racket['pixels], neither repeated.
}

@section[#:tag "ssl-online-evaluator"]{An online linear head}

@defproc[(ssl-online-evaluator
          [z-dim exact-positive-integer?]
          [#:classes classes exact-positive-integer?]
          [#:features features (unconstrained-domain-> online-features/c online-labels/c)
                      (lambda (extra _images labels . _) (values extra labels))]
          [#:val-features val-features
                          (or/c #f (unconstrained-domain-> online-features/c online-labels/c))
                          #f]
          [#:lr lr (>/c 0) 1e-4]
          [#:seed seed seed/c 0]
          [#:name name symbol? 'online])
         callback?]{
A callback that trains @racket[(Linear z-dim classes)] beside the fit, with
Adam, on features the training step has already computed. The step returns
@racket[(values loss extra)], and @racket[features] takes @racket[extra] and
the batch to features and labels; the default reads the batch as
@racket[(images labels ...)] and raises when a step with a loss returns no
@racket[extra]. Its results meet the same contract as a supplied
@racket[features]'s, and a violation blames the caller. A step whose loss is
@racket[#f] contributes nothing. Under the prefix @racket[name] it logs
@tt{train-acc} and @tt{train-loss} each step: @tt{online/train-acc} and so on.

The features are detached, cast to float32 and scored outside autocast with
no gradient scaler, so the fit's parameters, gradients and random streams are
the same with and without the head. A row labelled @racket[-100] is ignored:
the accuracy and the cross-entropy are means over the other rows, and a batch
with none logs 0 for both, where PyTorch's mean cross-entropy is NaN, and adds
no gradient. Each micro-batch backpropagates the cross-entropy divided by
@racket[run-accumulate-grad-batches], and the head steps wherever @racket[run-stepped?] holds: at the end of each window, at
each manual step, and at a step the gradient scaler rejected. It takes no step
in a @racket[skip-step!] window, and drops the gradients a
@racket[skip-epoch!] left. The width and the label count are checked on every
batch. The label range, @tt{[0, classes)} or @racket[-100], reads the host and
is checked only on the first training and first validation batch of each run.

With @racket[val-features], which takes the validation step's result and the
batch, it also logs @tt{val-acc} and @tt{val-loss} at each validation epoch's
end: means over the epoch's rows not labelled @racket[-100], and nothing for
an epoch with none, which takes one host read. Validation never steps the
head. The accuracy is a running signal in the trainer's mode and
augmentation; @racket[probe-evaluator] is the measurement.

The head is drawn on the CPU, whatever the default device, from its own
generator seeded by @racket[seed],
so building the callback draws from no random stream. The @tt{setup} of
every run, @racket[test] and @racket[predict] included, moves it to the run's
device, and @racket[(child-ref cb "head")] is the layer. A second @racket[fit]
keeps the head and starts a fresh Adam. @racket[validate] scores the head the
callback holds, and its @racket[#:ckpt-path] does not load the file's; a
@racket[fit] with that @racket[#:ckpt-path] does. Checkpoints carry pl_bolts'
@tt{state_dict} and @tt{optimizer_state} under the state key
@tt{ssl-online-evaluator/}@racket[name]. List the callback before any that
may raise in @tt{on-train-batch-end}: a resume from an exception that an
earlier callback raised at a window's end has the trainer's step for that
window but not the head's.

It follows pl_bolts' @tt{SSLOnlineEvaluator}, except: no dropout or hidden
layer; features from the training forward, not a second eval-mode forward
after the step; one step per window rather than per micro-batch; a seed of
its own; validation only when asked for; and @racket[#:classes] for
@tt{num_classes}.

@examples[#:eval train-eval
(define-trainer TinyOnline (net)
  (define-init () (set! net (Sequential (Flatten) (Linear 4 8))))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x _y)
    (define z (net x))
    (values (mse-loss z (zeros 8 8)) z)))
(define watched
  (fit (TinyOnline) (dataloader images #:batch-size 8) #:max-epochs 2 #:logger #f
       #:callbacks (list (ssl-online-evaluator 8 #:classes 4))))
(run-metric watched 'online/train-acc)]

Two views per image, with the features in a hash:

@examples[#:eval train-eval
(define-trainer TwoViews (net)
  (define-init () (set! net (Sequential (Flatten) (Linear 4 8))))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x _y)
    (define z (net (cat (list x (* -1 x)))))
    (values (mse-loss z (zeros 16 8)) (hash 'features z))))
(define two-views
  (fit (TwoViews) (dataloader images #:batch-size 8) #:max-epochs 1 #:logger #f
       #:callbacks (list (ssl-online-evaluator
                          8 #:classes 4
                          #:features (lambda (extra _views labels)
                                       (values (hash-ref extra 'features)
                                               (cat (list labels labels))))))))
(run-metric two-views 'online/train-loss)]
}

@defproc[(ssl-online-evaluator? [v any/c]) boolean?]{
Recognizes the callback.
}

@defthing[online-features/c flat-contract?]{
A floating-point tensor @tt{[N, D]} with @racket[N] positive.
}

@defthing[online-labels/c flat-contract?]{
An integer tensor @tt{[N]}.
}
