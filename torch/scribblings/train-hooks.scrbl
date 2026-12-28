#lang scribble/manual

@(require (only-in racket/string string-join)
          "common.rkt"
          torch/scribblings/labels
          (only-in torch/train/private/hooks
                   epoch-log epoch-only-log hook-batch? hook-form hook-formals
                   hook-log hook-name hook-order hook-sides hooks step-log))

@title[#:tag "train-hooks"]{Hooks}

Callbacks are C and the trainer is T. A hook defined by both runs the
callbacks first, in order, then the trainer, except where the table says
otherwise. Arguments follow the run; @tt{batch…} is the batch values.
@racket[log!] gives where a hook may log and its default: @tt{step} and
@tt{epoch} allow both with that default, @tt{epoch only} allows only per
epoch.

@(define (who h)
   (define sides (hook-sides h))
   (cond
     [(not (memq 'trainer sides)) "C"]
     [(not (memq 'callback sides)) "T"]
     [(eq? (hook-order h) 'trainer-first) "T, C"]
     [(eq? (hook-order h) 'by-kind) "C plain, T, C monitor and checkpoint"]
     [else "C, T"]))
@(define (arguments h)
   (define names (map symbol->string (hook-formals h)))
   (string-join (if (hook-batch? h) (append names (list "batch…")) names)))
@(define (log-cell h)
   (define rule (hook-log h))
   (cond
     [(equal? rule step-log) "step"]
     [(equal? rule epoch-log) "epoch"]
     [(equal? rule epoch-only-log) "epoch only"]
     [else "no"]))
@(define (defined-by h)
   (if (hook-form h)
       (racketidfont (symbol->string (hook-form h)))
       (tt "define-hook")))
@(define (hook-row h)
   (list (tt (symbol->string (hook-name h))) (defined-by h) (who h)
         (arguments h) (log-cell h)))

@tabular[#:sep @hspace[2]
         #:style 'boxed
         (cons (list @bold{hook} @bold{defined by} @bold{who}
                     @bold{arguments} @bold{@racket[log!]})
               (map hook-row hooks))]

The order of one @racket[fit], after Lightning 2.6.5, with
@italic{A} the @racket[#:accumulate-grad-batches]:

@itemlist[
 @item{@tt{configure-callbacks}; @tt{setup}; the device move;
       @tt{configure-optimizers}; @tt{on-fit-start}.}
 @item{With @racket[#:val] and sanity steps: @tt{on-sanity-check-start},
       a validation loop whose metrics are discarded,
       @tt{on-sanity-check-end}.}
 @item{As in Lightning, @racket[fit] leaves each layer's mode as the caller
       set it. A trainer with a layer in eval mode warns once, before
       @tt{on-train-start}, on the @racket['rktorch-train] topic and on
       @racket[(current-error-port)], where Lightning's warning is printed too.}
 @item{@tt{on-train-start}, then per epoch @tt{on-train-epoch-start} and per
       batch: the transfer hooks, @tt{on-train-batch-start}, the training
       step, @tt{on-before-zero-grad} on a window's first batch,
       @tt{on-before-backward} with the loss ÷ @italic{A},
       @tt{on-after-backward}, @tt{on-before-optimizer-step} at a window's
       end (before clip and step; after unscaling under a
       @racket['16-mixed] scaler, unless the window's last loss is
       @racket[#f], as @racket[fit] describes), the schedulers,
       @tt{on-train-batch-end}, and a validation loop when one is due.}
 @item{A @racket[#f] loss skips that batch's @tt{on-before-backward},
       backward pass and @tt{on-after-backward}. After @racket[skip-step!],
       @tt{on-before-optimizer-step} and the step do not run, unless the
       hook is the caller, in which case only the step is dropped. Either
       way @racket[run-global-step] and the per-step schedulers advance at
       the window's end.}
 @item{@tt{on-train-epoch-end} after the epoch's validation loop, then
       @tt{on-train-end}, @tt{on-fit-end} and @tt{teardown}. A fit with
       nothing left to train, resumed at its limit or stopped in
       @tt{on-fit-start}, runs neither @tt{on-train-start} nor
       @tt{on-train-end}, as in Lightning.}
 @item{With @racket[#:ckpt-path]: after @tt{setup} and before the device move,
       the hyperparameters, the trainer's @tt{on-load-checkpoint}, the
       parameters as that hook left them, each callback's
       @tt{on-load-checkpoint} and then, for @racket[fit] only,
       @tt{load-state!}, the last two only when the checkpoint holds callback
       states, as in Lightning, which since 2.5.0 also runs the last in
       evaluations; after @tt{on-fit-start}, the training state (the
       scaler, counters and metrics, optimizers and schedulers), for
       @racket[fit] only; after @tt{on-train-start}, the RNG states, the
       loaders' own @racket[#:generator]s included. From a checkpoint taken
       inside an epoch there is no sanity check and no
       @tt{on-train-epoch-start} for the resumed epoch, as in Lightning.
       After @tt{on-train-start} come:
       @itemlist[
        @item{the RNG states as they were at the epoch's start;}
        @item{the epoch's batches before the one the fit resumes at, drawn
              and discarded with no hook;}
        @item{the RNG states as they were at the save or, for an exception
              that restarts an accumulation window or a validation loop, at
              the window's or the loop's start;}
        @item{the rest of the saved batch. After a training batch's end, the
              step values logged but not yet published are taken without
              logging their row, and a validation loop runs when one is due.
              After a validation loop's end, nothing runs. An exception counts
              as a training batch's end if the optimizer had stepped on the
              batch's accumulation window, and as a validation loop's end if
              that loop had published its epoch values too; before that step,
              nothing runs;}
        @item{the batches from the one the fit resumes at: the batch after
              the saved one or, for an exception before the optimizer's step,
              the first batch of the failed batch's accumulation window.}]
       @racket[save-checkpoint!] runs the callbacks' @tt{state-dict}, then
       @tt{on-save-checkpoint} for the callbacks and then the trainer.}
 @item{A validation loop runs in eval mode with gradients off:
       @tt{on-validation-start}, @tt{on-validation-epoch-start}, per batch
       the transfer hooks, @tt{on-validation-batch-start}, the validation
       step and @tt{on-validation-batch-end}, then
       @tt{on-validation-epoch-end} and @tt{on-validation-end}; each layer
       then returns to the mode it had before the loop.}]

A callback that saves in @tt{on-train-batch-end}, such as
@racket[model-checkpoint] with @racket[#:every-n-train-steps], saves before
the trainer's own @tt{on-train-batch-end}. What the trainer does there after a
step is missing from the file, and the resumed fit never does it. Do it in
@tt{on-save-checkpoint} too, once per step. Here @racket[averaged] is the last
step averaged. Every file holds the average up to its step, so
@tt{on-train-start} sets it to @racket[run-global-step]. A save at an epoch's end needs none of this.

@examples[#:eval train-eval #:label #f #:no-prompt
(define (follow! average net averaged step)
  (when (> step averaged)
    (with-no-grad
      (for ([a (in-list (parameters average))]
            [p (in-list (parameters net))])
        (lerp! a p (tensor 0.1)))))
  step)
(define-trainer Averaged (net average averaged)
  (define-init ()
    (set! net (Linear 2 1))
    (set! average (Linear 2 1))
    (set! averaged 0))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-hook (on-train-start) (set! averaged (run-global-step run)))
  (define-hook (on-train-batch-end _loss _extra . _batch)
    (set! averaged (follow! average net averaged (run-global-step run))))
  (define-hook (on-save-checkpoint _tree)
    (set! averaged (follow! average net averaged (run-global-step run)))))
]
