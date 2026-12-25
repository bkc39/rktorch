#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title[#:tag "train-monitors"]{Monitoring a fit}

These callbacks only log or print. A logged value is float32, as every logged
number is, where Lightning's monitors log doubles and exact counts.

@defproc[(hparam-monitor [#:logging-interval interval (or/c #f interval/c) #f]
                         [#:log-momentum? momentum? boolean? #f]
                         [#:log-weight-decay? weight-decay? boolean? #f]
                         [#:hparams hparams (or/c 'all (listof symbol?)) 'all])
         callback?]{
Lightning's @tt{LearningRateMonitor}, with the trainer's hyperparameters. It logs
each optimizer's learning rate as @tt{lr-AdamW}, a second optimizer of the same
class as @tt{lr-AdamW-1}, and the groups of an optimizer with several as
@tt{lr-AdamW/pg1}, @tt{lr-AdamW/pg2}, with suffixes @tt{-momentum} (an Adam's
first beta) and @tt{-weight_decay}; optimizers with a scheduler are numbered
first. Each of @racket[hparams], by default all of @racket[trainer-hparams], is
@tt{hparam/}@italic{name}. With @racket['step] the values join the training row;
with @racket['epoch] they are a row of their own at the epoch's start; with
@racket[#f] each learning rate follows its scheduler's interval, and the rest are
logged at both. List it after the callbacks that set the values. Without a
logger, where Lightning raises, @racket[run-metric] still reads them.

@examples[#:eval train-eval
(define-trainer Annealed (net temperature)
  (define-init () (set! net (Linear 2 1)) (set! temperature 1.0))
  (define-hparams temperature)
  (define-optimizers (sgd (parameters net) #:lr 0.5))
  (define-training-step (x y) (mse-loss (net x) y)))
(define batches
  (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 2))
(void (fit (Annealed) batches #:max-epochs 1 #:log-every-n-steps 2
           #:logger (stdout-logger)
           #:callbacks (list (hparam-scheduler 'temperature (lambda (t) (/ 1.0 (add1 t))))
                             (hparam-monitor #:logging-interval 'step))))]}

@defproc[(hparam-monitor? [v any/c]) boolean?]{
Recognizes the callback.}

@defproc[(update-monitor [#:block-of block-of (-> string? (or/c #f string?)) parameter-block]
                         [#:every-n-steps every (or/c #f exact-positive-integer?) #f])
         callback?]{
Logs, for each block of each optimizer's parameters, the L2 norm of its parameters
as @tt{param-norm/}@italic{block}, of its gradients as
@tt{grad-norm/}@italic{block}, and of its gradients times their learning rates over
the parameter norm as @tt{update-ratio/}@italic{block}. For SGD without momentum,
weight decay or clipping that ratio is the relative size of the step; otherwise it
is not. The values are taken just before the step and before clipping, with the
mixed-precision scale divided out. The trainer's own
@tt{on-before-optimizer-step} runs after the callbacks', so the norms miss a
change it makes to the gradients; one made in @tt{on-after-backward} they see. A
window whose step was dropped earlier computes nothing. @racket[block-of] maps a
parameter's name to its block, or to @racket[#f] to leave it out; a parameter the
optimizer holds and the trainer does not is left out too. With several optimizers
the block is prefixed with
the optimizer's name, as in @tt{grad-norm/AdamW-1/net.0}. The norms stay on the
device until the row is published. They are computed only for the rows the fit
publishes, or with @racket[every] a number, at every @racket[every]th window; the
next row published then has the last ones computed, which may be of an earlier
window.

@examples[#:eval train-eval
(void (fit (Annealed) batches #:max-epochs 1 #:log-every-n-steps 2
           #:logger (stdout-logger)
           #:callbacks (list (update-monitor))))]}

@defproc[(update-monitor? [v any/c]) boolean?]{
Recognizes the callback.}

@defproc[(parameter-block [name string?]) string?]{
The name through its first numeric part, or without its last part if it has none.
A name of one part is its own block.

@examples[#:eval train-eval
(parameter-block "student.blocks.3.attn.qkv.weight")
(parameter-block "student.norm.weight")]}

@defproc[(throughput-monitor
          [#:batch-size-fn batch-size-fn
           (or/c #f (unconstrained-domain-> exact-nonnegative-integer?)) #f]
          [#:length-fn length-fn
           (or/c #f (unconstrained-domain-> exact-nonnegative-integer?)) #f]
          [#:window-size window-size (and/c exact-integer? (>=/c 2)) 100])
         callback?]{
Lightning's @tt{ThroughputMonitor}, for @racket[fit]'s training batches. Each row
has @tt{train/time}, the seconds since training began without validation,
@tt{train/batches}, @tt{train/samples}, with @racket[length-fn] @tt{train/lengths}, and
@tt{train/live_bytes}, the bytes @racket[native-memory-use] reports for the run's
device. Once @racket[window-size] batches have passed it adds, over that window,
@tt{train/device/batches_per_sec}, @tt{train/device/samples_per_sec}, with
@racket[length-fn] @tt{train/device/items_per_sec}, and @tt{train/host_share}, the
share of the time spent between one batch's end and the next one's start: loading
and transfer, and also checkpoint saves and what later callbacks do there. The
share leaves out a batch before which a metric was read from the device, by a
published row or by @racket[run-metric], since that waits for the device, and is
absent from a window with no other batch. After a validation the time is measured
from its end.
Each epoch logs @tt{train/gc_ms}, the milliseconds of garbage collection. The
functions take the batch's values; without @racket[batch-size-fn] a batch's size
is its first tensor's leading dimension. Unlike Lightning it never waits for the
device, so on a GPU a rate is exact only over a window that spans published rows,
and training work still queued when a validation starts counts as validation.
A resumed fit counts from zero, and after a resume inside an epoch
@tt{train/time} includes loading that epoch's earlier batches again.

@examples[#:eval train-eval
(define r (fit (Annealed) batches #:max-epochs 3 #:logger #f
               #:callbacks (list (throughput-monitor #:window-size 5))))
(for/list ([key '(train/samples train/device/samples_per_sec train/host_share)])
  (run-metric r key))]}

@defproc[(throughput-monitor? [v any/c]) boolean?]{
Recognizes the callback.}

@defproc[(model-summary [#:max-depth depth (and/c exact-integer? (>=/c -1)) 1]
                        [#:out out (or/c #f output-port?) #f])
         callback?]{
Lightning's @tt{ModelSummary}: when a fit starts, prints the trainer's layers with
their types, parameter counts and modes, then the totals. @racket[depth] is the
number of levels, @racket[-1] for all and @racket[0] for no output. As in
Lightning, except at depth 1 a layer held in several places is listed only where it
is first met, so it is missing if that is deeper than @racket[depth]. @racket[out]
is by default @racket[current-output-port]. Unlike Lightning's, the table has no
FLOPs or input and output size columns, the size uses each parameter's own dtype,
and the @tt{other params} row counts only the parameters the trainer holds outside
its layers, at every depth.

@examples[#:eval train-eval
(void (fit (Annealed) batches #:max-epochs 1 #:logger #f
           #:callbacks (list (model-summary))))]}

@defproc[(model-summary? [v any/c]) boolean?]{Recognizes the callback.}
