#lang scribble/manual

@(require (for-syntax racket/base
                      (only-in syntax/parse/pre id this-syntax)
                      (only-in torch/train/private/hooks
                               callback-hook? definable-hooks hook-batch?
                               hook-formals hook-name))
          (only-in syntax/parse/define define-syntax-parse-rule)
          "common.rkt"
          torch/scribblings/labels
          (for-label (only-in torch/data/loader dataloader dataloader?
                              tensor-dataset)))

@title[#:tag "train"]{Training}

@defmodule[torch/train]

A trainer is a layer whose body forms are a method's steps and hooks, and
@racket[fit] runs it in Lightning 2.6.5's loop order.

@defform[(define-trainer (name . args) option ... body-form ...)
         #:grammar
         ([args (arg ...) (arg ... . rest-id)]
          [arg id
               [id default-expr]
               (code:line keyword id)
               (code:line keyword [id default-expr])]
          [option (code:line #:contract contract-expr)
                  (code:line #:predicate id)
                  (code:line #:automatic-optimization? boolean)]
          [body-form (define-field id expr)
                     (define-field id)
                     (define-field* [id expr] ...+)
                     (define-forward forward-formals body ...+)
                     (define-optimizers body ...+)
                     (define-callbacks body ...+)
                     (define-hparams field-id ...+)
                     (define-training-step step-formals body ...+)
                     (define-validation-step step-formals body ...+)
                     (define-test-step step-formals body ...+)
                     (define-predict-step step-formals body ...+)
                     (define-hook (hook-id . hook-formals) body ...+)
                     definition
                     expr]
          [step-formals (input ...) (input ... . rest-id)]
          [input id [id : input-contract-expr]])
         #:contracts ([contract-expr contract?]
                      [input-contract-expr contract?])]{
Defines a trainer: a layer whose body also holds a method's steps and hooks, the
analogue of a @tt{LightningModule}. The header, @racket[#:contract],
@racket[#:predicate], @racket[define-field] and constructor variables work as in
@racket[define-layer]. The other @tt{define-} forms are optional and appear at most
once, @racket[define-hook] once per @racket[hook-id]. The bodies of steps and hooks
see the fields, the constructor variables, @racket[run] and @racket[log!], and so
does a function defined in the body that only they call. A @racket[step-formals]
input written @racket[[id : input-contract-expr]] is checked as
@racket[define-forward] checks an input.

@racket[save-checkpoint!] writes each argument that is a
@racket[checkpoint-value/c], tensors included; the trainer keeps these as long as it
lives. Other arguments, such as layers and procedures, are not saved. A layer declared
as a field has its weights saved. The logger receives the arguments that are reals,
strings, symbols, booleans or lists of those.

@examples[#:eval train-eval
(define-trainer (Line #:lr [lr 0.05])
  (define-field net (Linear 1 1))
  (define-optimizers (sgd (parameters net) #:lr lr))
  (define-training-step (x y)
    (define loss (mse-loss (net x) y))
    (log! 'train/loss loss #:on-epoch? #t)
    loss))
(define xs (tensor '((0.0) (1.0) (2.0) (3.0))))
(define r (fit (Line) (dataloader (tensor-dataset xs (* 2 xs)) #:batch-size 2)
               #:max-epochs 3 #:logger #f))
(run-global-step r)
(real? (run-metric r 'train/loss))]

Neither of these raises an error. A layer argument that no body form uses is not
registered, so it is not trained, moved or saved. An optimizer made in the
constructor keeps its original parameters, so training a @racket[layer-copy] does not
update the copy. Declare the layer with @racket[define-field], and make the optimizer
in @racket[define-optimizers].

An older form, @racket[(define-trainer name (field ...) option ... body-form ...)]
with a @racket[define-init], is still accepted.}

@defform[(define-callback (name . args) option ... cb-form ...)
         #:grammar
         ([option (code:line #:contract contract-expr)
                  (code:line #:predicate id)
                  (code:line #:kind plain)
                  (code:line #:kind monitor)
                  (code:line #:kind checkpoint)]
          [cb-form (define-field id expr)
                   (define-field id)
                   (define-field* [id expr] ...+)
                   (define-state-key expr)
                   (define-hook (hook-id . hook-formals) body ...+)
                   (define-reader (reader-id) maybe-contract body ...+)
                   (define-last-checkpoints body ...+)
                   (define-best-checkpoint body ...+)
                   definition
                   expr]
          [maybe-contract (code:line) (code:line #:contract result-contract-expr)])
         #:contracts ([contract-expr contract?]
                      [result-contract-expr contract?])]{
Defines a callback, Lightning's @tt{Callback}: reusable code that hooks into the
loop. The header, @racket[#:contract], @racket[#:predicate], @racket[define-field]
and constructor variables work as in @racket[define-layer]. Declare what hooks assign
with @racket[define-field]; settings that never change can stay arguments.

@examples[#:eval train-eval
(define-callback (every-n-batches n)
  (define-field* [seen 0] [fired 0])
  (define-hook (on-train-batch-end loss extra . batch)
    (set! seen (add1 seen))
    (when (zero? (modulo seen n))
      (set! fired (add1 fired))))
  (define-reader (fired) fired))
(define counter (every-n-batches 2))
(void (fit (Line) (dataloader (tensor-dataset xs (* 2 xs)) #:batch-size 2)
           #:max-epochs 2 #:logger #f #:callbacks (list counter)))
(every-n-batches-fired counter)]

Callbacks run in list order before the trainer's hook. A @racket[checkpoint]
callback runs after every other callback. @racket[monitor] and
@racket[checkpoint] callbacks run after the trainer's
@racket[on-train-epoch-end], so they see what it logged. Nothing is saved
unless the callback defines the @racket[state-dict] and @racket[load-state!]
hooks; only @racket[fit] runs @racket[load-state!]. Messages name a callback by
its @racket[name].

A callback is a layer; @racket[fit] moves it with the trainer. A trainer can make its
own callback in the constructor and return it from @racket[define-callbacks]. If the
callback is a field, its parameters and buffers are in the trainer's state dict. If it
is a constructor variable they are not, and @racket[to] on the trainer does not move
it. Make it a field when @racket[define-optimizers] optimizes its parameters:
@racket[save-checkpoint!] refuses an optimizer whose parameters are not the trainer's.
A step, hook or @racket[define-forward] may not use any other layer held in a
constructor variable. A callback serves one fit at a time: a fit run inside a hook of
another needs its own.

An older form, @racket[(define-callback name (field ...) option ... cb-form ...)] with
a @racket[define-init], is still accepted.}

@defform[(define-init init-formals init-body ...+)]{
The constructor of the older forms of @racket[define-trainer] and
@racket[define-callback]: its arguments, and its body. A field starts as the argument
of the same name, or as @racket[#f], and @racket[init-body] assigns the others with
@racket[set!]. The forms with a header do not take one.}

@defform[(define-optimizers body ...+)]{
Lightning's @tt{configure_optimizers}. Called by @racket[fit] after
@racket[setup] and the device move. Returns optimizers, @racket[scheduler?]
values (stepped once per epoch) and @racket[scheduler-config] values.
Automatic optimization takes exactly one optimizer.}

@defform[(define-callbacks body ...+)]{
Lightning's @tt{configure_callbacks}: the callbacks the method cannot work
without, as values or lists. They run before @racket[fit]'s
@racket[#:callbacks], and they replace any of those callbacks of the same
type.}

@defform[(define-hparams field-id ...+)]{
Names the fields that hold schedulable real hyperparameters.
@racket[set-hparam!] sets them, the logger receives them at fit start, and
checkpoints carry them. @racket[(define-field lr)] makes the argument @racket[lr] a
field. Each must hold a real once the constructor returns; otherwise constructing the
trainer raises @racket[exn:fail:contract] naming the field. A schedule may write the
field, so a procedure value made in the constructor, as by
@racket[(define g (lambda () lr))], may not read it; write
@racket[(define (g) lr)].}

@deftogether[(@defform[(define-training-step step-formals body ...+)]
              @defform[(define-validation-step step-formals body ...+)]
              @defform[(define-test-step step-formals body ...+)]
              @defform[(define-predict-step step-formals body ...+)])]{
The steps; @racket[step-formals] receive the values of one batch. The
training step answers a loss (a floating @racket[scalar-tensor/c]),
@racket[(values loss extra)], or @racket[#f], which skips that batch's
backward pass; the window's optimizer step still runs, on the gradients of
its other batches. The other steps answer one value, which reaches
their batch-end hook. The predict step's values are collected by
@racket[predict].}

@defform[(define-hook (hook-id . hook-formals) body ...+)]{
Defines the hook @racket[hook-id] from @secref["train-hooks"]. The name, the
side and the arity are checked at compile time. @racket[state-dict] and
@racket[load-state!] name hooks here; in the body those identifiers keep
their @racketmodname[torch/nn] meaning.
@examples[#:eval train-eval
(eval:error (define-callback (typo) (define-hook (on-batch-end) (void))))]}

@defform[(define-state-key expr)]{
The callback's key in a checkpoint (a @racket[state-key/c]). The default is
the callback's name.}

@defform[(define-reader (reader-id) maybe-contract body ...+)
         #:grammar
         ([maybe-contract (code:line) (code:line #:contract result-contract-expr)])]{
Binds @racket[name]@racketidfont{-}@racket[reader-id], a procedure that takes
one callback and returns the value of the @racket[body]. The body can read the
fields and the constructor variables but not @racket[set!] them, and @racket[run]
is not bound there.

With @racket[#:contract], the reader is exported with the callback's predicate
as its argument contract and @racket[result-contract-expr] as its result
contract; this is allowed only at module level. Without it, the reader is not
exported.
@examples[#:eval train-eval
(define-callback (batch-counter)
  (define-field seen 0)
  (define-hook (on-train-batch-end loss extra . batch) (set! seen (add1 seen)))
  (define-reader (seen) seen))
(define batches (batch-counter))
(void (fit (Line) (dataloader (tensor-dataset xs (* 2 xs)) #:batch-size 2)
           #:max-epochs 2 #:logger #f #:callbacks (list batches)))
(batch-counter-seen batches)]}

@defform[(define-last-checkpoints body ...+)]{
The files this @racket[checkpoint] callback offers to @racket[#:ckpt-path]
@racket['last], as a @racket[(listof path-string?)]. Of the offered files that
exist, across all callbacks, the newest is loaded; of two equally new ones, the
first by path.

The body runs once, before @racket[setup], and only when @racket[#:ckpt-path]
is @racket['last]; on a new callback the fields then hold only what the
constructor gave them. Like a reader's body, it can read the fields and the
constructor variables but not @racket[set!] them. A result that is not a list of paths raises
@racket[exn:fail:contract].

Lightning looks only at the files of @tt{ModelCheckpoint} and
@tt{OnExceptionCheckpoint}.}

@defform[(define-best-checkpoint body ...+)]{
This @racket[checkpoint] callback's best file for @racket[#:ckpt-path]
@racket['best], or @racket[#f] before it has saved one. The body runs as
@racket[define-last-checkpoints]'s does, when @racket[#:ckpt-path] is
@racket['best]. A result that is neither @racket[#f] nor a path raises
@racket[exn:fail:contract].

Several configured callbacks may define it, but @racket['best] then raises.
Lightning takes the first one and warns.}

@defidform[run]{Bound in hook and step bodies to the current @racket[run?].}

@defform[(log! key value option ...)]{
@racket[(run-log! run key value option ...)]; a bare @racket[log!] is that
procedure.}

@section{Running}

@defproc[(fit [trainer trainer?]
              [train dataloader?]
              [#:val val (or/c #f dataloader?) #f]
              [#:max-epochs max-epochs (or/c #f exact-positive-integer?) #f]
              [#:max-steps max-steps (or/c #f exact-positive-integer?) #f]
              [#:device device (or/c #f device?) #f]
              [#:logger logger logger-spec/c (stdout-logger)]
              [#:callbacks callbacks (listof callback?) '()]
              [#:accumulate-grad-batches accumulate exact-positive-integer? 1]
              [#:gradient-clip-val clip-val (or/c #f (>/c 0)) #f]
              [#:gradient-clip-algorithm clip-algorithm clip-algorithm/c 'norm]
              [#:precision precision precision/c '32-true]
              [#:check-val-every-n-epoch val-every exact-positive-integer? 1]
              [#:val-check-interval val-interval val-check-interval/c #f]
              [#:num-sanity-val-steps sanity exact-nonnegative-integer? 2]
              [#:limit-train-batches limit-train limit/c 1.0]
              [#:limit-val-batches limit-val limit/c 1.0]
              [#:log-every-n-steps log-every exact-positive-integer? 50]
              [#:fast-dev-run fast-dev-run fast-dev-run/c #f]
              [#:ckpt-path ckpt-path ckpt-path/c #f])
         run?]{
Trains @racket[trainer] in the order of @secref["train-hooks"] and answers
the finished run. Keywords follow Lightning's @tt{Trainer}. A
@racket[#:device] of @racket[#f] leaves the trainer where it is and sends
each batch to the trainer's device. @racket[log!] reduces on the device and
reads to the host at the end of every @racket[#:log-every-n-steps]-th
accumulation window of the fit, counted across epochs, at the step of a
@racket[request-stop!], and at each epoch end, in one transfer for all keys.
The logger gets a training row, and a validation epoch's row, labelled with
the windows ended before the current one, where under manual optimization
each batch ends one whatever it steps; the first window's row is at step
0, and an epoch's training row before any window ends is at step -1. Each row carries
the key @racket['epoch], @racket[run-epoch], unless one was logged. A
per-step value logged in a validation loop reaches the logger at each
validation batch, apart from the training values and without
@racket['epoch], labelled 0, 1, … with the validation batches the fit has run
outside the sanity check; in @racket[validate] and @racket[test], with the
batches of that call.
@racket[#:max-steps] bounds @racket[run-global-step]; a @racket[skip-epoch!] at
every epoch's first batch ends no window, so a fit bounded by
@racket[#:max-steps] alone does not end, as in Lightning. @racket[#:fast-dev-run] runs that
many batches (one for @racket[#t]) of one epoch, with no sanity check, no loggers and no
@racket[monitor] or @racket[checkpoint] callbacks, so it refuses a
@racket[#:ckpt-path] of @racket['best] or @racket['last]. If an @racket[exn:fail]
or @racket[exn:break] is raised, @racket[fit] runs each callback's
@racket[on-exception] and then @racket[teardown] with breaks disabled, and
re-raises the exception; a break issued meanwhile is absorbed if breaks were
enabled when @racket[fit] was called, and stays pending otherwise. A loop that
leaves a loader early stops its @racket[#:workers] threads. As Lightning's fetcher, a
loop pulls a sized loader without @racket[#:workers] no further than its last batch, so
a shuffled loader that its batch size divides evenly orders its next epoch otherwise
than a loop run to exhaustion; a loader with @racket[#:workers] prefetches to the end,
as torch's multi-process loader does.
@racket[#:precision] @racket['auto-mixed] picks @racket['bf16-mixed] where the
device supports it and @racket['16-mixed] otherwise; @racket['16-mixed] scales
the loss with a @racket[grad-scaler], unscales before
@racket[on-before-optimizer-step], and on the CPU runs as
@racket['bf16-mixed], as Lightning does. A mixed precision runs the training
and validation steps under @racket[call-with-autocast] and no other hook, with
@racket[#:cache-enabled? #f] as Lightning, so a @racket[manual-step!] reaches
the step's later forwards. Under a scaler, a window whose last batch returns
@racket[#f] runs @racket[on-before-optimizer-step] and the clip on the still
scaled gradients, then neither steps nor updates the scale, and counts as a
step, as Lightning does. @racket[#:gradient-clip-val] clips each optimizer's
parameters after @racket[on-before-optimizer-step], by
@racket[clip-grad-norm!] or, for @racket['value], @racket[clip-grad-value!];
under a scaler, clipping with a fused optimizer raises before the first batch,
where Lightning raises at the clip.

@examples[#:eval train-eval
(define-trainer (Mixed)
  (define-field net (Linear 2 1))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y)))
(define mixed (fit (Mixed) (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 4)
                   #:max-epochs 1 #:logger #f #:precision 'auto-mixed
                   #:gradient-clip-val 0.5))
(list (run-precision mixed) (run-grad-scaler mixed))
]

@racket[#:ckpt-path] resumes from a checkpoint; @secref["train-hooks"] says
what is restored at which hook. Where the fit resumes depends on where the
checkpoint was taken:
@itemlist[
 @item{at an epoch end: at the next epoch;}
 @item{at the fit's end: at the epoch it ended on;}
 @item{at a training batch's end or a validation loop's end: in the same
       epoch, at the next batch;}
 @item{at an exception in a training batch: in the same epoch, at the next
       batch if the optimizer had stepped on the failed batch's accumulation
       window, and otherwise at that window's first batch.}]
The fit then runs to @racket[#:max-epochs]. A fit resumed at an epoch boundary
runs the sanity check after the callback states are restored, as in
Lightning. A fit resumed inside an epoch runs neither the sanity check nor
that epoch's @tt{on-train-epoch-start}, as in Lightning.
@itemlist[
 @item{Refused before any hook runs:
       @itemlist[
        @item{a checkpoint taken anywhere but an epoch end, a training
              batch's end, a validation loop's end, an exception in a
              training batch, and the fit's end;}
        @item{a checkpoint whose loop counters, hyperparameters, logged
              values, logging book, RNG states, grad-scaler state, or
              optimizer and scheduler states are missing or malformed. The
              RNG states include the loaders' own @racket[#:generator]
              states and, in a checkpoint taken inside an epoch, the states
              at the epoch's start and, where it holds them, where the
              resume goes on from;}
        @item{a checkpoint taken inside an epoch whose record of the training
              loader's @racket[#:workers] and @racket[#:prefetch] is
              malformed. A missing record only warns;}
        @item{a checkpoint taken inside an epoch whose count of the batches
              the training loader had drawn for (@tt{"batches_drawn"}) is
              not an exact integer from the saved batch's index, plus one
              unless the save was at an exception whose resume restarts the
              batch's window, to the epoch's batch count. Without the count
              the fit resumes as if the loader had drawn for the batches
              through the saved one;}
        @item{a checkpoint that resumes at an epoch above
              @racket[#:max-epochs];}
        @item{a checkpoint saved under a @racket[current-generator], when the
              one in effect as @racket[fit] is called is @racket[#f] or on
              another device;}
        @item{for a checkpoint taken inside an epoch, a training loader that
              yields another number of batches per epoch than at the save,
              counted after @racket[#:limit-train-batches].}]}
 @item{Refused as it is restored: a trainer that does not hold the
       checkpoint's parameters and buffers, strictly, which leaves its
       parameters and hyperparameters unchanged; a trainer that configures a
       different number of optimizers or schedulers, or an optimizer of another
       kind; a @racket[#:weights-only?] checkpoint, with Lightning's message
       when the optimizers are restored; a device stream's state (the
       @tt{"cuda"} entry) its device refuses, before any other stream is
       restored, since before any hook only its dtype and shape are checked.
       Every refusal names the file and keeps the error's kind.}
 @item{Skipped with a warning on the @racket['rktorch-train] topic and stderr:
       a saved hyperparameter the trainer does not define, a callback
       state no callback claims, and a saved @racket[current-generator] state
       when a hook has set the parameter to @racket[#f] by the time it is
       restored.}
 @item{Also warned on the @racket['rktorch-train] topic and stderr:
       @itemlist[
        @item{in the saving run, a save that is not
              @racket[#:weights-only?], made in @tt{on-train-epoch-end} by a
              @racket[#:kind checkpoint] or @racket[#:kind monitor] callback,
              when that callback or a later one logs after it in the hook;}
        @item{in the saving run, a save that is not
              @racket[#:weights-only?], made in @tt{on-train-batch-end} by
              any callback, when that callback, a later one or the trainer
              logs after it in the hook;}
        @item{at the resume, a checkpoint that holds the state of a training
              or validation loader's own @racket[#:generator] when that
              loader has none, or the other way round. A checkpoint written
              before the loaders' generators were saved holds none;}
        @item{at the resume, a checkpoint taken inside a
              gradient-accumulation window;}
        @item{at the resume, a checkpoint taken inside an epoch whose
              training loader had another @racket[#:workers] or
              @racket[#:prefetch] than this fit's, or that does not record
              them.}]}
 @item{Restored:
       @itemlist[
        @item{the RNG streams: the default streams,
              @racket[current-generator]'s, Racket's
              @racket[current-pseudo-random-generator], and the training and
              validation loaders' own @racket[#:generator]s;}
        @item{the values logged and not yet published, with what
              @racket[run-metric] and @racket[run-metrics] read.}]
       A checkpoint taken inside an epoch also holds the RNG streams as they
       were at the epoch's start, just after @tt{on-train-epoch-start}, and
       the accumulation factor in effect at the save. To resume inside the
       epoch, the fit:
       @itemlist[
        @item{sets the accumulation factor to the saved one. It holds until
              the epoch ends, and the next epoch starts from
              @racket[#:accumulate-grad-batches]. A factor that
              @racket[gradient-accumulation-scheduler] set in
              @tt{on-train-epoch-start} therefore holds, though that hook
              does not run again;}
        @item{restores the RNG streams of the epoch's start;}
        @item{draws from its own training loader the batches before the one
              it goes on from and discards them;}
        @item{restores the RNG streams of @tt{"resume_rng"}, where the file
              has it, and otherwise those of the save;}
        @item{finishes the saved batch, as @secref["train-hooks"] says, and
              trains on.}]
       So a resumed fit draws the same batches, logs the same rows and reads
       the same values as the uninterrupted one, which Lightning's does not.
       Its epoch means include the batches before the save. The hooks before
       the first epoch, such as @tt{on-train-start}, do run again, as in
       Lightning, so what they log is in the resumed epoch's rows too.}
 @item{Not in the file:
       @itemlist[
        @item{what is logged in @tt{on-train-epoch-end} after the save. The
              resumed epoch reads the value logged an epoch earlier
              instead;}
        @item{what a later callback's @tt{on-train-epoch-end} changes in its
              state;}
        @item{the epoch's row, which goes to the loggers after the
              @tt{on-train-epoch-end} hooks, @racket[model-checkpoint]'s save
              among them. If the process is killed between the save and the
              row, the resumed fit starts at the next epoch and that row is
              never logged. The weights are not affected.}]
       Lightning 2.6.5 behaves the same. By where the save is made:
       @itemlist[
        @item{from a plain callback or the trainer's own hook: the save comes
              before or during the trainer's logging, and the resume warns;}
        @item{from a @racket[#:kind checkpoint] or @racket[#:kind monitor]
              callback, or @racket[model-checkpoint]: the resume is exact
              when the save comes after every callback that logs or changes
              its state in @tt{on-train-epoch-end}. A later log warns in the
              saving run, since the file cannot know; a later state change
              does not warn.}]
       A save in @tt{on-train-batch-end} has the same limit. In that hook the
       callbacks run before the trainer. The save is exact when nothing after
       it in the hook, a later callback or the trainer, logs or changes its
       state. A checkpoint taken inside an epoch also leaves out:
       @itemlist[
        @item{the gradients of a save inside an accumulation window. The
              resumed window steps on the gradients of its remaining batches
              only, as in Lightning. A window whose step @racket[skip-step!]
              dropped before the save takes no step in the resumed fit
              either, but a hook that reads gradients in it sees only those
              of the remaining batches;}
        @item{the step row due at the saved batch. The saving fit logs it
              if it goes on after the save, and the resumed fit does not;}
        @item{a stop requested earlier in the saved batch, such as a
              @racket[request-stop!] in @tt{training-step}. The saving fit
              ends the epoch after that batch, and the resumed fit trains
              on, as in Lightning, without the validation loop that only the
              stop made due.}]
       Since it draws the epoch's earlier batches again, such a resume is
       sure to be exact only with the saving fit's training loader: the same
       dataset, @racket[#:batch-size], @racket[#:shuffle?],
       @racket[#:drop-last?], @racket[#:collate], @racket[#:workers] and
       @racket[#:prefetch], and a @racket[#:generator] if it had one. Another
       number of batches per epoch is refused. Another @racket[#:workers] or
       @racket[#:prefetch] warns, and so does a @racket[#:generator] that
       only one of the two loaders has. The rest is not checked. With another
       @racket[#:workers], a dataset or @racket[#:collate] that draws random
       numbers draws others, from the resumed epoch on. With another
       @racket[#:workers] or @racket[#:prefetch], the loader's own
       @racket[#:generator] can be left in another state, so the later epochs
       can be ordered differently.
       A checkpoint taken at an exception has limits of its own:
       @itemlist[
        @item{a resume that restarts the failed batch's accumulation window,
              of one batch or more, or a validation loop has the RNG streams
              of the window's or the loop's start (@tt{"resume_rng"}), so
              what runs again draws again, in a @racket[Dropout] say, what it
              draws in the uninterrupted fit. A file can lack the entry: an
              older one, or one from a fit that had itself resumed inside
              that window. The resume then first draws every batch the saved
              loader had drawn for (@tt{"batches_drawn"}), trains on those
              from the window's start on, and has the RNG streams of the
              failure, so a @racket[Dropout] draws other numbers. The
              batches are still the uninterrupted fit's, in its order, to
              the epoch's end, and so are the later epochs' if the training
              loader has its own @racket[#:generator]. A loader without one
              seeds each epoch's shuffle from the CPU stream;}
        @item{if the failure came before the optimizer stepped on the batch's
              accumulation window, a failure to fetch the batch included, the
              resume restarts that window from its first batch. What the
              window's batches had logged by then, the failed batch's own
              values included, counts twice in the epoch's values, a buffer
              they had updated, such as a batch norm's running statistics,
              is updated twice, a callback that counts or accumulates over
              batches in its state counts the ones that run again twice, and
              a validation loop that ran inside the window runs again;}
        @item{if it came after that step, the resume trains on from the next
              batch, as in Lightning. The scheduler step or hook that failed
              does not run again, nor do the window's scheduler steps after
              it, so a schedule whose step raised stays one step behind. If
              @tt{on-train-batch-end} or a scheduler's step failed, neither
              fit logs the step row due at that batch;}
        @item{a validation loop that was due after that step and had not
              published its epoch values runs first, from its first batch,
              and what it had logged before the failure is dropped, though
              not what a callback had accumulated in its state.
              Lightning runs only the number of batches that were left, and
              none when a hook failed and not the validation step;}
        @item{a validation loop that failed in @tt{on-validation-end} had
              published them, so it does not run again, as in Lightning. The
              callbacks after the one that failed miss that loop's end, a
              @racket[model-checkpoint] its save included;}
        @item{if that step was the last that @racket[#:max-steps] allows, the
              resumed fit has nothing left to train and runs no validation
              loop, as in Lightning;}
        @item{with manual optimization, a training step that fails after its
              @racket[manual-step!] runs again and steps the optimizer again,
              as in Lightning;}
        @item{a break inside the optimizer's step, after some parameters have
              moved, restarts the window too, so those parameters step
              twice.}]}]

@racket['best] loads the file that the run's one callback with
@racket[define-best-checkpoint] offers, such as a @racket[model-checkpoint]'s
best file. With no such callback, several, or one that has not saved, it
raises. @racket['last] loads the newest existing file that the callbacks with
@racket[define-last-checkpoints] offer. A @racket[model-checkpoint] offers its
directory's @tt{last} files, and an @racket[on-exception-checkpoint] its file.
With none, it warns and trains from the start, as Lightning does. Both are
resolved once @tt{configure-callbacks} has run, since its callbacks take part.
The file they name is refused as a path would be, and what refuses a path
before any hook refuses it before any other hook.

@examples[#:eval train-eval
(define-trainer (Resumed)
  (define-field net (Linear 2 1))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y)))
(define resume-path (build-path (find-system-path 'temp-dir) "resumed.ckpt"))
(define resume-data (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 4))
(define-callback (epoch-saver)
  #:kind checkpoint
  (define-hook (on-train-epoch-end) (save-checkpoint! run resume-path))
  (define-last-checkpoints (list resume-path)))
(define saver (epoch-saver))
(void (fit (Resumed) resume-data #:max-epochs 2 #:logger #f #:callbacks (list saver)))
(define resumed (fit (Resumed) resume-data #:max-epochs 3 #:logger #f
                     #:ckpt-path 'last #:callbacks (list saver)))
(list (run-epoch resumed) (run-global-step resumed))
(delete-file resume-path)
]

The contract also requires @racket[#:max-epochs], @racket[#:max-steps] or
@racket[#:fast-dev-run]; a @racket[define-training-step]; a
@racket[define-optimizers] under automatic optimization; a
@racket[define-validation-step] with @racket[#:val]; limits that select at
least one batch; an integer @racket[#:val-check-interval] no larger than the
number of training batches @racket[#:limit-train-batches] selects; and, under
manual optimization, no
@racket[#:accumulate-grad-batches] above 1 and no
@racket[#:gradient-clip-val].}

@defproc[(validate [trainer trainer?]
                   [loader dataloader?]
                   [#:device device (or/c #f device?) #f]
                   [#:logger logger logger-spec/c (stdout-logger)]
                   [#:callbacks callbacks (listof callback?) '()]
                   [#:limit-val-batches limit limit/c 1.0]
                   [#:ckpt-path ckpt-path ckpt-path/c #f])
         run?]{
Lightning's @tt{Trainer.validate}: one validation loop on its own. It runs
@racket[setup] @racket['validate], the @racket[on-validation-*] hooks and
@racket[teardown], with no sanity check and no optimizer. The trainer needs a
@racket[define-validation-step]. The metrics are in the run's
@racket[run-metrics], where Lightning returns a list of them.
@racket[early-stopping], @racket[timer] and @racket[model-checkpoint] neither
stop it nor save, but an @racket[on-exception-checkpoint] saves when it raises,
as Lightning's does. @racket[#:ckpt-path] restores the parameters and
hyperparameters and runs each callback's @tt{on-load-checkpoint}, but not its
@tt{load-state!}, unlike Lightning since 2.5.0. A checkpoint saved during the
validation holds the callbacks' own states, not the file's. @racket['best] and
@racket['last] resolve as in @racket[fit].

@examples[#:eval train-eval
(define-trainer (Scored)
  (define-field net (Linear 1 1))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))
(define scored (Scored))
(define scored-data (dataloader (tensor-dataset xs (* 2 xs)) #:batch-size 2))
(define (val-loss) (run-metric (validate scored scored-data #:logger #f) 'val-loss))
(define before (val-loss))
(void (fit scored scored-data #:max-epochs 5 #:logger #f))
(< (val-loss) before)]}

@defproc[(test [trainer trainer?]
               [loader dataloader?]
               [#:device device (or/c #f device?) #f]
               [#:logger logger logger-spec/c (stdout-logger)]
               [#:callbacks callbacks (listof callback?) '()]
               [#:limit-test-batches limit limit/c 1.0]
               [#:ckpt-path ckpt-path ckpt-path/c #f])
         run?]{
The test loop: @racket[setup] @racket['test], the @racket[on-test-*] hooks,
@racket[teardown]. The trainer needs a @racket[define-test-step].
@racket[#:ckpt-path] is as in @racket[validate].}

@defproc[(predict [trainer trainer?]
                  [loader dataloader?]
                  [#:device device (or/c #f device?) #f]
                  [#:callbacks callbacks (listof callback?) '()]
                  [#:limit-predict-batches limit limit/c 1.0]
                  [#:return-predictions? return-predictions? boolean? #t]
                  [#:ckpt-path ckpt-path ckpt-path/c #f])
         (or/c list? void?)]{
The predict loop; answers the predict step's output per batch. Nothing is
logged. The trainer needs a @racket[define-predict-step].
With @racket[#:return-predictions? #f] the outputs are not kept and the result is
void, for use with @racket[prediction-writer].
@racket[#:ckpt-path] is as in @racket[validate].}

@deftogether[(@defproc[(trainer? [v any/c]) boolean?]
              @defproc[(callback? [v any/c]) boolean?])]{
Recognize the instances of @racket[define-trainer] and
@racket[define-callback] types.}

@section[#:tag "train-checkpoints"]{Checkpoints}

@defproc[(save-checkpoint! [r run?] [path path-string?]
                           [#:weights-only? weights-only? boolean? #f])
         void?]{
Lightning's @tt{Trainer.save_checkpoint}. It writes:
@itemlist[
 @item{the trainer's parameters and buffers, its @racket[define-hparams] fields
       and constructor arguments;}
 @item{the loop's position and counters, and, for a save in
       @tt{on-train-epoch-end}, whether the trainer's hook had run
       (@tt{"epoch_end_logged"}); for a save inside an epoch (at a training
       batch's end, a validation loop's end, or an exception in a training
       batch), the batch's index, and, unless @racket[#:weights-only?], the
       RNG states as they were at the epoch's start, after
       @tt{on-train-epoch-start}, the accumulation factor then in effect,
       whether @racket[skip-step!] dropped the window's step
       (@tt{"skip_window"}), @racket[run-stepped?] (@tt{"stepped"}), the
       epoch's batch count, the training loader's @racket[#:workers] and
       @racket[#:prefetch] (@tt{"training_loader"}), how many of the epoch's
       batches that loader had drawn for (@tt{"batches_drawn"}) and, at an
       exception, where a resume goes on from (@tt{"resumes_as"}) and, if
       that is the start of an accumulation window or of a validation loop
       that had begun, the RNG states as they were there
       (@tt{"resume_rng"}), unless the fit had itself resumed inside that
       window;}
 @item{@racket[run-metrics], and the values logged and not yet published
       (@tt{"metric_book"}), which a resumed fit publishes and reads as the
       uninterrupted one would;}
 @item{each optimizer's and scheduler's state, and the grad scaler's;}
 @item{every callback's @tt{state-dict} under its state key;}
 @item{the RNG states: the CPU stream, the run's device stream,
       @racket[current-generator]'s, Racket's
       @racket[current-pseudo-random-generator] and, in a @racket[fit], the
       training and validation loaders' own @racket[#:generator]s.}]

The file is safetensors with Lightning's key names; @racket[load-state!] reads
the model out of it with @racket[#:rename]. The callbacks' @tt{state-dict}
hooks run first, then each callback's @tt{on-save-checkpoint} and the
trainer's with the checkpoint as a hash whose top level they may change, and a
key they add must be a string. Only the top level is a copy: the values under
it are the trainer's and the callbacks' own, as in Lightning, so mutating one
changes what later saves see. The optimizers' tensors under
@tt{"optimizer_states"} are their own too, live on the run's device as torch's
@tt{Optimizer.state_dict} gives them, not the host copies
@racket[optimizer-state-dict] returns. The file is written to a temporary name and
renamed, so a failed save leaves @racket[path] as it was. A run that has not
started, as in @tt{on-load-checkpoint}, cannot be saved, as Lightning raises
without a trainer attached; neither can a tree whose safetensors header would
be over 100 MB, nor, with or without @racket[#:weights-only?], a trainer with
two hyperparameters spelled the same (an interned and an uninterned symbol), since
the file keys them by name. The run @racket[fit] returns can be saved, as Lightning's
@tt{save_checkpoint} after @tt{fit}: its counters, optimizer and callback state
are the run's at the fit's end, its weights the trainer's current ones.

@racket[#:weights-only?] keeps the model, the hyperparameters and the loop's
position, as Lightning's @tt{weights_only}; only the trainer's
@tt{on-save-checkpoint} runs. Under @racket[ema-weight-averaging] the model is the
average, weights-only or not; a @racket[spike-guard] record holds the training
weights. A checkpoint taken at an epoch end,
a batch end, a validation end, an exception in a training batch or after the
fit can be resumed; one taken elsewhere is written but @racket[fit] refuses
it.}

@defproc[(read-checkpoint [path path-string?])
         (hash/c string? checkpoint-value/c #:immutable #t)]{
The checkpoint at @racket[path] as the hash the @tt{on-save-checkpoint} hooks
saw, with every hash immutable and every tensor on the CPU. As safetensors does,
it refuses a file whose header is over 100 MB.}

@defthing[checkpoint-value/c flat-contract?]{
The values a checkpoint holds: booleans, exact rationals, flonums (including
infinities, NaN and @racket[-0.0]), strings, interned symbols, tensors of any
@racket[dtype/c], pairs and lists of these, and @racket[eq?],
@racket[eqv?] or @racket[equal?] hashes of these that hold their keys strongly. An
@racket[eq?] hash's keys must keep their identity through a read: interned
symbols, fixnums, booleans and @racket['()]; an @racket[eqv?] hash's may also be
flonums and exact rationals. No key may hold a tensor or a mutable hash, which a
read gives back as a different key. A value that contains itself is not one.
They read back @racket[equal?] but for tensors, each a new CPU tensor of the
same dtype, shape and elements, one tensor wherever the saved one was held;
hashes come back immutable and of the same comparison.}

@defproc[(load-from-checkpoint [make-trainer (unconstrained-domain-> trainer?)]
                               [path path-string?]
                               [#:device device (or/c #f device?) #f]
                               [#:strict? strict? boolean? #t]
                               [#:init-args init-args
                                (hash/c symbol? any/c #:immutable #t)
                                (hasheq)])
         trainer?]{
Lightning's @tt{load_from_checkpoint}: applies @racket[make-trainer] to the
constructor arguments the checkpoint saved, with @racket[init-args]
replacing them by formal name, sets the @racket[define-hparams] fields, logging
one warning on the @racket['rktorch-train] topic for the saved hparams the
trainer lacks, which Lightning drops the same way, runs the
trainer's @tt{on-load-checkpoint} with a run that has not started, loads the
parameters and buffers, strictly unless @racket[strict?] is @racket[#f], and
moves the trainer to @racket[device]. A tensor under @racket["state_dict"] that
the hook changed in place loads as changed, as in Lightning. The whole file is
checked before @racket[make-trainer] runs, but the optimizer, scheduler and
callback state, which only the hook sees, is read only for a trainer that has
one. An argument that was not a
@racket[checkpoint-value/c], such as a layer, was not saved; without an entry in
@racket[init-args] it raises an error naming the formal.

As Lightning filters the saved arguments to the class's signature, a saved
keyword that @racket[make-trainer] does not take, saved positional arguments
past its arity, and any values a rest formal saved are dropped with one warning
on the @racket['rktorch-train] topic naming them and the path. Saved rest values
never reach @racket[make-trainer], as Lightning never passes saved @tt{*args};
an @racket[init-args] entry under the rest formal's name is passed after the
saved positional arguments when @racket[make-trainer] takes a rest argument, so
it fills any optional positionals first. Arguments are matched by position and
keyword, not by name, so a positional formal that became a keyword keeps its
default. A keyword @racket[make-trainer] takes that the checkpoint did not save
comes from the @racket[init-args] entry under its name (@racket[#:lr] from
@racket['lr]); a required one without an entry raises naming it and the path. A
count of positional arguments @racket[make-trainer] does not accept raises
naming the count the checkpoint saved, the count an @racket[init-args] rest entry
supplied when it supplied any, the arity it accepts and the path; a procedure
that takes the saved arguments and supplies the others can be passed instead. A
name in @racket[init-args] that is neither is ignored, as Lightning ignores a
keyword its constructor does not take. A checkpoint whose hooks removed
@tt{hyper_parameters} or @tt{trainer_hparams} loads them as empty, as
Lightning's @tt{.get} does.

@examples[#:eval train-eval
(define-trainer (Kept width #:rate [rate 0.1])
  (define-field net (Linear 2 width))
  (define-field rate)
  (define-hparams rate)
  (define-optimizers (sgd (parameters net) #:lr rate))
  (define-training-step (x y) (mse-loss (net x) y)))
(define kept-path (build-path (find-system-path 'temp-dir) "kept.ckpt"))
(define (save-at-end r) (save-checkpoint! r kept-path))
(void (fit (Kept 1 #:rate 0.05)
           (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 4)
           #:max-epochs 2 #:logger #f
           #:callbacks (list (lambda-callback #:on-train-end save-at-end))))
(define tree (read-checkpoint kept-path))
(list (hash-ref tree "global_step") (hash-ref tree "init_formals"))
(trainer-hparams (load-from-checkpoint Kept kept-path))
(delete-file kept-path)
]}

@defproc[(model-checkpoint [#:dirpath dirpath path-string?]
                           [#:filename filename (or/c #f checkpoint-filename/c) #f]
                           [#:monitor monitor (or/c #f symbol?) #f]
                           [#:verbose? verbose? boolean? #f]
                           [#:save-last save-last boolean? #f]
                           [#:save-top-k save-top-k save-top-k/c 1]
                           [#:save-weights-only? weights-only? boolean? #f]
                           [#:mode mode (or/c 'min 'max) 'min]
                           [#:auto-insert-metric-name? auto-insert? boolean? #t]
                           [#:every-n-train-steps every-n-train-steps
                                                  (or/c #f exact-nonnegative-integer?) #f]
                           [#:every-n-epochs every-n-epochs (or/c #f exact-nonnegative-integer?) #f]
                           [#:save-on-train-epoch-end on-epoch-end (or/c 'auto boolean?) 'auto]
                           [#:enable-version-counter? version-counter? boolean? #t])
         model-checkpoint?]{
Lightning's @tt{ModelCheckpoint}, a @racket['checkpoint] callback. It saves with
@racket[save-checkpoint!] into @racket[dirpath] every @racket[#:every-n-epochs]
epochs (1 when neither trigger is given) or every @racket[#:every-n-train-steps]
optimizer steps, during @racket[fit] only, never in the sanity check, and at most
once per @racket[run-global-step]. It keeps the @racket[#:save-top-k] best by
@racket[#:monitor] under @racket[#:mode] (all for @racket[-1], none for 0; NaN
counts as worst), reading the monitor as @racket[run-metric] does, and deletes a
file that leaves the top @italic{k} unless the fit resumed from it. Without
@racket[#:monitor] it keeps the latest. A @racket[#:monitor] key missing when it
saves warns until a validation loop has run and then raises; a step-triggered
save whose key is missing waits for the next @tt{on-validation-end} when saves
happen at validation end, and is dropped when they happen at the train epoch end. At
@tt{setup} for a fit it warns when @racket[dirpath] already holds files. A save
that raises leaves the paths and scores as they were before it.

An epoch-triggered save happens in @tt{on-train-epoch-end} when validation runs
every epoch at the epoch end or not at all, and otherwise in
@tt{on-validation-end}, unless @racket[#:save-on-train-epoch-end] says which.

Files are named from @racket[#:filename], by default
@tt{epoch=}@italic{E}@tt{-step=}@italic{S}@tt{.ckpt}:
@itemlist[
 @item{@tt["{name}"] inserts a metric, @tt{epoch} or @tt{step}, written
       @tt{name=}value unless @racket[#:auto-insert-metric-name?] is
       @racket[#f];}
 @item{@tt["{name:.2f}"] formats it, and @tt["{epoch:02d}"] or @tt["{step:02d}"]
       pads the count; a logged value is a flonum, so a @tt{d} field naming a
       metric raises, as Lightning's does;}
 @item{a name already taken gets @tt{-v1}, @tt{-v2}, …;}
 @item{@racket[#:save-last] also writes @tt{last.ckpt} after each save, and at
       @tt{on-train-end} when no epoch or step has triggered a save, in this
       fit or, with the same @racket[dirpath], in the one it resumed from.}]

Its state, under Lightning's state key, carries the best and @italic{k}-th paths
and scores, the @tt{last} path, the global step of the last save an epoch or a
step triggered and whether a step-triggered save waits for the next
@tt{on-validation-end}. @racket[fit] restores it in full only when
@racket[dirpath] is the one it was saved from, and otherwise only the best path
and the waiting save, with a warning. Unlike Lightning's, the full restore
includes the current score, the order of the kept files, the step of the last
triggered save and the waiting save, so a resumed fit keeps, deletes and writes
what the uninterrupted one would have, except that it never deletes the file it
resumed from. Also unlike Lightning's, a file saved just before a
@racket[#:save-last] save carries the path that save writes as its @tt{last}
path, so a resume from it overwrites that file instead of writing a second,
numbered one.

@examples[#:eval train-eval
(require (only-in racket/file delete-directory/files make-temporary-directory)
         (only-in racket/path file-name-from-path))
(define-trainer (Watched)
  (define-field net (Linear 2 1))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))
(define watched-dir (make-temporary-directory))
(define watched-data (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 4))
(define best-two (model-checkpoint #:dirpath watched-dir #:monitor 'val-loss #:save-top-k 2
                                   #:filename "{epoch}-{val-loss:.3f}" #:save-last #t))
(void (fit (Watched) watched-data #:val watched-data #:max-epochs 3 #:logger #f
           #:callbacks (list best-two)))
(map path->string (directory-list watched-dir))
(file-name-from-path (model-checkpoint-best-model-path best-two))
(run-epoch (fit (Watched) watched-data #:val watched-data #:max-epochs 4 #:logger #f
                #:callbacks (list best-two) #:ckpt-path 'last))
(delete-directory/files watched-dir)
]}

@deftogether[(@defproc[(model-checkpoint? [v any/c]) boolean?]
              @defproc[(model-checkpoint-best-model-path [cb model-checkpoint?]) (or/c #f string?)]
              @defproc[(model-checkpoint-best-model-score [cb model-checkpoint?]) (or/c #f flonum?)]
              @defproc[(model-checkpoint-best-k-models [cb model-checkpoint?])
                       (hash/c string? flonum? #:immutable #t)]
              @defproc[(model-checkpoint-last-model-path [cb model-checkpoint?]) (or/c #f string?)])]{
Lightning's @tt{best_model_path}, @tt{best_model_score}, @tt{best_k_models} and
@tt{last_model_path}; @racket[#f] before the first save.}

@deftogether[(@defproc[(on-exception-checkpoint
                        [#:dirpath dirpath path-string?]
                        [#:filename filename (and/c string? (not/c "")) "on_exception"])
                       on-exception-checkpoint?]
              @defproc[(on-exception-checkpoint? [v any/c]) boolean?])]{
Lightning's @tt{OnExceptionCheckpoint}: in @tt{on-exception} it saves to
@racket[dirpath]/@racket[filename]@tt{.ckpt}, and a run that ends without an
exception, a @racket[validate], @racket[test] or @racket[predict] included,
deletes that file in @tt{teardown}; a failed run keeps it. It writes nothing
and warns, leaving any earlier file in place, after a native fault has disabled
the library, and when the run fails before its @racket[#:ckpt-path] is fully
restored. Lightning saves in the second case too, over the file being resumed
from when the two are one.
@racket[#:ckpt-path] @racket['last] considers the file.}

@section{The run}

@deftogether[(@defproc[(run? [v any/c]) boolean?]
              @defproc[(run-trainer [r run?]) trainer?]
              @defproc[(run-stage [r run?]) (or/c #f run-stage/c)]
              @defproc[(run-epoch [r run?]) exact-nonnegative-integer?]
              @defproc[(run-global-step [r run?]) exact-nonnegative-integer?]
              @defproc[(run-batch-index [r run?])
                       (or/c #f exact-nonnegative-integer?)]
              @defproc[(run-optimizers [r run?]) (listof optimizer?)]
              @defproc[(run-device [r run?]) device?]
              @defproc[(run-stepped? [r run?]) boolean?]
              @defproc[(run-metric [r run?] [key symbol?]
                                   [#:default default any/c #f])
                       any]
              @defproc[(run-metrics [r run?])
                       (hash/c symbol? real? #:immutable #t)])]{
The loop state. @racket[run-stage] is the entry's stage from @racket[setup]
to @racket[teardown], and @racket[#f] once the run has finished.
@racket[run-epoch] is Lightning's @tt{current_epoch}.
@racket[run-global-step] counts the accumulation windows ended, also a
window whose step @racket[skip-step!] dropped or whose every loss was
@racket[#f].
@racket[run-stepped?] is whether the current training batch ended one.
@racket[run-metric] reads one key to the host: inside an epoch the latest
step value, in an epoch-end hook and after the epoch its reduction, and for a
key logged both per step and per epoch the newer of the two. Inside the
training loop a per-step key answers the training loop's latest value, also
when a validation loop logs the same key, and after a loop's epoch closes its
reduction answers in that loop's hooks over the other loop's values. A key logged
only per epoch answers the running reduction of the current epoch, read once
until the next @racket[log!] of that key. A value is a flonum, the one
Lightning's @tt{.item()} gives, so a logged @racket[0.1] reads back as
@racket[0.10000000149011612].}

@deftogether[(@defproc[(run-schedulers [r run?]) (listof scheduler-config?)]
              @defproc[(run-estimated-stepping-batches [r fit-run/c])
                       exact-nonnegative-integer?])]{
The schedulers @racket[define-optimizers] returned, as Lightning's
@tt{lr_scheduler_configs}, a bare schedule as an @racket['epoch] one, and
Lightning's @tt{estimated_stepping_batches}, which @racket[define-optimizers]
can read. A validate, test or predict run has no schedulers.}

@deftogether[(@defproc[(run-max-epochs [r fit-run/c]) (or/c #f exact-positive-integer?)]
              @defproc[(run-max-steps [r fit-run/c]) (or/c #f exact-positive-integer?)])]{
Lightning's @tt{trainer.max_epochs} and @tt{trainer.max_steps}: the limits the
fit runs to, @racket[#f] for one not given, where Lightning has -1. With
@racket[#:fast-dev-run] they are 1 and its number of batches.

@examples[#:eval train-eval
(define-trainer (Limited)
  (define-field net (Linear 2 1))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y)))
(define limited
  (fit (Limited) (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 2)
       #:max-steps 6 #:logger #f))
(run-max-epochs limited)
(run-max-steps limited)]}

@deftogether[(@defproc[(run-precision [r run?]) (or/c '32-true '16-mixed 'bf16-mixed)]
              @defproc[(run-grad-scaler [r run?]) (or/c #f grad-scaler?)]
              @defproc[(run-accumulate-grad-batches [r run?]) exact-positive-integer?])]{
The precision @racket[fit] resolved @racket[#:precision] to, the scaler a
@racket['16-mixed] run steps through, and the accumulation factor of the
current epoch.}

@defproc[(request-stop! [r fitting-run/c]) void?]{
Lightning's @tt{should_stop}: the current batch finishes, then the
validation loop and the epoch-end and fit-end hooks run. Requested before an
epoch's first batch, the epoch runs no batch.}

@defproc[(skip-step! [r step-pending-run/c]) void?]{
Drops the pending optimizer step. The window's backward passes still run,
@racket[on-before-optimizer-step] is not called unless it is the caller, and
@racket[run-global-step] and the per-step schedulers still advance.}

@defproc[(skip-epoch! [r batch-start-run/c]) void?]{
Lightning's @racket[-1] from @tt{on_train_batch_start}. Once every
@racket[on-train-batch-start] hook of the batch has run, the rest of the
epoch is skipped, its validation loop included.}

@section{Logging}

@defproc[(run-log! [r logging-run/c]
                   [key symbol?]
                   [value metric-value/c]
                   [#:progress? progress? boolean? #f]
                   [#:on-step? on-step? boolean? @#,elem{the hook's default}]
                   [#:on-epoch? on-epoch? boolean? @#,elem{the hook's default}]
                   [#:reduce reduce reduce/c 'mean]
                   [#:batch-size batch-size (or/c #f exact-positive-integer?) #f]
                   [#:logger? logger? boolean? #t])
         void?]{
Lightning's @tt{self.log}. A metric is known by its name, so two symbols spelled
the same are one metric. The values allowed for @racket[#:on-step?] and
@racket[#:on-epoch?], and their defaults, are the hook's, from
@secref["train-hooks"]; @racket[#:on-step? #t] or @racket[#:on-epoch? #f]
in a hook that logs only per epoch is a contract violation. An epoch
@racket['mean] is weighted by @racket[#:batch-size], by default the leading
dimension of the first tensor in the batch, searched through nested lists, or 1
without one. A hook that runs outside a batch, such as
@racket[on-train-epoch-start], has no batch to measure, and its values weigh 1.
A mean over weight 0 (only zero-row batches) is @racket[+nan.0], as
in Lightning. The value is detached
before it is accumulated, so a logged loss keeps no graph alive, and, as in
Lightning, a tensor that is not @racket['float32] or @racket['float64] is
converted to @racket['float32] first. A Racket number is kept as the nearest
@racket['float32], as Lightning makes it a tensor of the default dtype, and a
reduction is computed in the dtype of what it accumulates, so every value read
back is Lightning's @tt{.item()}.}

@defthing[gen:training-logger any/c]{
The generic interface of a logger, with the methods below.}

@deftogether[(@defproc[(training-logger? [v any/c]) boolean?]
              @defproc[(logger-log-hyperparams! [logger training-logger?]
                                                [params (hash/c symbol? any/c)])
                       any]
              @defproc[(logger-log-metrics! [logger training-logger?]
                                            [metrics (hash/c symbol? real?)]
                                            [step (integer-in -1 #f)])
                       any]
              @defproc[(logger-finalize! [logger training-logger?]
                                         [status (or/c 'success 'failed)])
                       any])]{
A logger receives the hyperparameters once at fit start, the host metrics at
each read, and @racket['failed] when the entry point raises.}

@defproc[(stdout-logger [#:out out output-port? (current-output-port)])
         training-logger?]{Prints each metrics read as one line.}

@deftogether[(@defproc[(jsonl-logger [dir path-string?]
                                     [#:exists exists
                                      (or/c 'error 'append 'replace) 'error])
                       training-logger?]
              @defproc[(csv-logger [dir path-string?]
                                   [#:exists exists
                                    (or/c 'error 'append 'replace) 'error])
                       training-logger?])]{
Write @tt{metrics.jsonl} or @tt{metrics.csv} and
@tt{hparams.rktd} under @racket[dir]. A @tt{metrics.csv} row is
@tt{step,key,value}, its key quoted as RFC 4180 has it when it holds a comma,
a quote or a newline.}

@section{Callbacks}

@(define-syntax-parse-rule (defproc-lambda-callback body ...)
   #:with (argument ...)
   (for/list ([h (in-list (filter callback-hook? definable-hooks))])
     (define name (hook-name h))
     (define procedure/c
       (if (hook-batch? h)
           'procedure?
           `(procedure-arity-includes/c ,(add1 (length (hook-formals h))))))
     (datum->syntax this-syntax
                    `[,(string->keyword (symbol->string name)) ,name
                      (or/c #f ,procedure/c) #f]))
   (defproc (lambda-callback
             [#:state-key state-key state-key/c "lambda-callback"]
             argument ...)
     callback?
     body ...))

@defproc-lambda-callback{
Lightning's @tt{LambdaCallback}: one keyword per callback hook of
@secref["train-hooks"]. Each procedure takes the run first, then the hook's
arguments.
@examples[#:eval train-eval
(define report
  (lambda-callback #:on-train-epoch-end
                   (lambda (r)
                     (printf "epoch ~a: ~a\n" (run-epoch r) (run-metric r 'train/loss)))))
(void (fit (Line) (dataloader (tensor-dataset xs (* 2 xs)) #:batch-size 2)
           #:max-epochs 2 #:logger #f #:callbacks (list report)))]}

@defproc[(prediction-writer [dirpath path-string?]
                            [#:max-shard-size size exact-positive-integer? (* 512 1024 1024)]
                            [#:exists exists (or/c 'error 'replace) 'error])
         callback?]{
Writes each batch's output of @racket[predict] to safetensors files in
@racket[dirpath], keeping at most @racket[size] bytes and one batch in memory, and a
copy of the largest tensor while a file is written. A batch that needs a file to
itself is written straight from the output: a tensor on a device or not contiguous
then takes two host copies, and one that is both takes three. An output is a
@racket[prediction/c]; anything else raises at its batch. Batch 12's
entries are named @tt{12}, or @tt{12.}@italic{key} for a hash and
@tt{12.}@italic{i} for a list, in @tt{predictions-00001.safetensors} and so on.
@tt{predictions.safetensors.index.json}, in Hugging Face's format, says which file
holds each entry; it is written last, so a directory without it is incomplete.
Its metadata holds the number of @tt{batches}, each batch's number of
@tt{entries}, the @tt{run} id that every file's metadata repeats, and under
@tt{hashes} the batches whose keys alone would read as a list's. A file holds at
most @racket[size] bytes and 100,000 entries, or one batch; a batch whose names and
shapes need more than safetensors' 100 MB header raises. A directory that already
holds predictions is refused unless @racket[exists] is @racket['replace], which
deletes them when the predict loop starts, after @racket[#:ckpt-path] has loaded.
To write another format, use @racket[lambda-callback]'s
@racket[#:on-predict-batch-end].

@examples[#:eval train-eval
(define-trainer (Doubling)
  (define-predict-step (x _y) (* 2 x)))
(define out-dir (make-temporary-directory))
(predict (Doubling) scored-data #:return-predictions? #f
         #:callbacks (list (prediction-writer out-dir)))
(for/list ([p (in-predictions out-dir)]) (tensor->list p))
(delete-directory/files out-dir)]}

@defproc[(prediction-writer? [v any/c]) boolean?]{Recognizes the callback.}

@defproc[(in-predictions [dirpath path-string?]) sequence?]{
The outputs a @racket[prediction-writer] wrote, in batch order, as CPU tensors, a
hash as a @racket[hasheq]. One file is open at a time. Raises if the index or a
file it names is missing, if a file's entries are not the ones the index gives it,
or if a file is from another run than the index, as after two writers in one
directory or a rewrite during the reading.}

@defthing[prediction/c contract?]{
A tensor, a list of tensors, or an immutable hash from symbols to tensors.}

@section{Optimization}

@defproc[(scheduler-config [s scheduler?]
                           [#:interval interval interval/c 'epoch]
                           [#:frequency frequency exact-positive-integer? 1])
         scheduler-config?]{
Lightning's @tt{lr_scheduler} dictionary. An @racket['epoch] scheduler
steps at the end of every @racket[frequency]-th epoch; a @racket['step]
scheduler steps at the end of an accumulation window whose last batch is a
multiple of @racket[frequency] batches into the epoch, also when the window's
step was dropped, so with @racket[#:accumulate-grad-batches] 2 and
@racket[frequency] 2 it steps at every window end. Return it from @racket[define-optimizers].}

@defproc[(scheduler-config? [v any/c]) boolean?]{
Recognizes @racket[scheduler-config] values.}

@deftogether[(@defproc[(scheduler-config-scheduler [c scheduler-config?]) scheduler?]
              @defproc[(scheduler-config-interval [c scheduler-config?]) interval/c]
              @defproc[(scheduler-config-frequency [c scheduler-config?])
                       exact-positive-integer?])]{
The fields of a @racket[scheduler-config].}

@deftogether[(@defproc[(hparam [tr trainer?] [name symbol?]) real?]
              @defproc[(set-hparam! [tr trainer?] [name symbol?] [v real?])
                       void?]
              @defproc[(trainer-hparams [tr trainer?])
                       (hash/c symbol? real? #:immutable #t)])]{
Read and write the fields named by @racket[define-hparams]; another
@racket[name] is a contract violation. The next hook reads the written value
from the field. Reading a field a hook has set to a non-real raises an error
naming it.
@examples[#:eval train-eval
(define-trainer (Tuned #:lr [lr 0.1])
  (define-field net (Linear 1 1))
  (define-field lr)
  (define-hparams lr)
  (define-optimizers (sgd (parameters net) #:lr lr))
  (define-training-step (x y) (mse-loss (net x) y)))
(define tuned (Tuned))
(set-hparam! tuned 'lr 0.5)
(list (hparam tuned 'lr) (trainer-hparams tuned))
]}

@deftogether[(@defproc[(manual-backward! [r manual-run/c] [loss loss/c])
                       void?]
              @defproc[(manual-step! [r manual-run/c] [opt optimizer?]) void?]
              @defproc[(manual-zero-grads! [r manual-run/c] [opt optimizer?])
                       void?])]{
Manual optimization, inside a @racket[define-training-step] of a trainer
defined with @racket[#:automatic-optimization? #f]; the loop then zeroes,
backpropagates, clips and steps nothing, and steps no schedule; it still
clears every gradient before a validation within the epoch, as Lightning's
@tt{on_validation_model_zero_grad} does after each manual batch.
@racket[manual-zero-grads!] runs the @racket[on-before-zero-grad] hooks, then
@racket[zero-grads!]. @racket[manual-backward!] scales the loss under a
@racket['16-mixed] scaler and runs @racket[backward!] between
@racket[on-before-backward] and @racket[on-after-backward].
@racket[manual-step!] unscales, runs @racket[on-before-optimizer-step], steps
and advances @racket[run-global-step], once per call. @racket[opt] must be one
of the optimizers @racket[define-optimizers] returned, as Lightning's
@tt{LightningOptimizer} wraps them.
@examples[#:eval train-eval
(define-trainer (Halves)
  #:automatic-optimization? #f
  (define-field net (Linear 2 1))
  (define-optimizers (values (sgd (parameters net) #:lr 0.1) (sgd (parameters net) #:lr 0.01)))
  (define-training-step (x y)
    (for ([opt (in-list (run-optimizers run))])
      (manual-zero-grads! run opt)
      (manual-backward! run (mse-loss (net x) y))
      (manual-step! run opt))
    #f))
(run-global-step (fit (Halves) (dataloader (tensor-dataset (randn 8 2) (randn 8 1))
                                           #:batch-size 4)
                      #:max-epochs 1 #:logger #f))
]}

@defproc[(hparam-scheduler [name symbol?]
                           [curve (-> exact-nonnegative-integer? real?)]
                           [#:interval interval interval/c 'step])
         callback?]{
Sets the trainer's hparam @racket[name] to @racket[(curve (run-global-step run))]
at each training batch start, or to @racket[(curve (run-epoch run))] at each
epoch start. It holds nothing between hooks: the value depends only on the step or
epoch, so one instance serves any number of fits, one at a time.}

@defproc[(param-group-scheduler [key schedulable-key/c]
                                [curve (-> exact-nonnegative-integer? real?)]
                                [#:optimizer optimizer exact-nonnegative-integer? 0]
                                [#:groups groups
                                 (or/c #f (non-empty-listof exact-nonnegative-integer?)) #f]
                                [#:interval interval interval/c 'step])
         callback?]{
The same for @racket[key] of the selected parameter groups (every group for
@racket[#f]) of the @racket[optimizer]-th optimizer, written as an absolute
value. The curve's values are reals for @racket['beta1], @racket['beta2] and
@racket['eps], and @racket[(>=/c 0)] for the other keys; a value the optimizer
rejects, such as a negative RMSprop @racket['eps], raises naming the callback.

@examples[#:eval train-eval
(require (only-in racket/math pi))
(define-trainer (Dino)
  (define-field net (Linear 4 2))
  (define-optimizers (adamw (weight-decay-param-groups net #:weight-decay 0.04) #:lr 1e-3))
  (define-training-step (x y) (mse-loss (net x) y)))
(define wd (lambda (t) (+ 0.04 (* 0.18 (- 1 (cos (* pi (/ t 8))))))))
(define r (fit (Dino) (dataloader (tensor-dataset (randn 16 4) (randn 16 2)) #:batch-size 4)
               #:max-steps 8 #:logger #f
               #:callbacks (list (param-group-scheduler 'weight-decay wd #:groups '(0)))))
(define opt (car (run-optimizers r)))
(list (param-group-ref opt 0 'weight-decay) (param-group-ref opt 1 'weight-decay))
]}

@deftogether[(@defproc[(hparam-scheduler? [v any/c]) boolean?]
              @defproc[(param-group-scheduler? [v any/c]) boolean?])]{
Recognize the schedule callbacks.}

@defproc[(gradient-accumulation-scheduler [scheduling accumulation-scheduling/c])
         callback?]{
Lightning's @tt{GradientAccumulationScheduler}: from each epoch key of
@racket[scheduling] on, accumulate that many batches; a missing epoch 0 means
1. It needs automatic optimization and @racket[#:accumulate-grad-batches] 1,
and raises at @racket[on-train-start] otherwise.
@racket[run-estimated-stepping-batches] still counts with the fit's
@racket[#:accumulate-grad-batches], as Lightning's does.
@examples[#:eval train-eval
(define-trainer (Plain)
  (define-field net (Linear 2 1))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y)))
(run-global-step (fit (Plain) (dataloader (tensor-dataset (randn 16 2) (randn 16 1))
                                          #:batch-size 2)
                      #:max-epochs 2 #:logger #f
                      #:callbacks (list (gradient-accumulation-scheduler (hasheqv 1 4)))))
]}

@section{Contracts}

@deftogether[(@defthing[stage/c contract?]
              @defthing[run-stage/c contract?]
              @defthing[limit/c contract?]
              @defthing[val-check-interval/c contract?]
              @defthing[precision/c contract?]
              @defthing[clip-algorithm/c contract?]
              @defthing[fast-dev-run/c contract?]
              @defthing[interval/c contract?]
              @defthing[schedulable-key/c contract?]
              @defthing[accumulation-scheduling/c contract?]
              @defthing[reduce/c contract?]
              @defthing[state-key/c contract?]
              @defthing[ckpt-path/c contract?]
              @defthing[save-top-k/c contract?]
              @defthing[checkpoint-filename/c contract?])]{
The keyword values: @racket['fit], @racket['validate], @racket['test] or
@racket['predict]; a run's stage; a batch count or a fraction of the loader; a
batch count or a fraction of the epoch; @racket['32-true], @racket['16-mixed],
@racket['bf16-mixed] or @racket['auto-mixed]; @racket['norm] or
@racket['value]; a boolean or a batch count; @racket['step] or
@racket['epoch]; the parameter-group keys a schedule callback can write; an
immutable non-empty hash from epochs to accumulation factors; @racket['mean],
@racket['sum], @racket['max] or @racket['min]; a non-empty string;
@racket[#f], a path, @racket['last] or @racket['best]; an integer of at least
@racket[-1]; a file-name pattern whose fields are @tt["{name}"],
@tt["{name:.Nf}"] or @tt["{name:0Nd}"].}

@deftogether[(@defthing[scalar-tensor/c contract?]
              @defthing[metric-value/c contract?]
              @defthing[loss/c contract?]
              @defthing[logger-spec/c contract?])]{
A one-element tensor; a real or such a tensor; such a tensor of a floating
dtype; @racket[#f], a logger or a list of loggers.}

@deftogether[(@defthing[fitting-run/c contract?]
              @defthing[batch-start-run/c contract?]
              @defthing[step-pending-run/c contract?]
              @defthing[logging-run/c contract?]
              @defthing[manual-run/c contract?]
              @defthing[fit-run/c contract?])]{
A run inside an active @racket[fit]; inside an @racket[on-train-batch-start]
hook; in a training batch whose optimizer step is pending; in a hook that
may log; inside a manual training step; of @racket[fit], finished or not.}

@include-section["train-hooks.scrbl"]
@include-section["train-stopping.scrbl"]
@include-section["train-weights.scrbl"]
@include-section["train-monitors.scrbl"]
