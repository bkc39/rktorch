#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title[#:tag "train-stopping"]{Stopping a fit}

@defproc[(early-stopping [monitor symbol?]
                         [#:min-delta min-delta (and/c rational? (>=/c 0)) 0.0]
                         [#:patience patience exact-nonnegative-integer? 3]
                         [#:verbose? verbose? boolean? #f]
                         [#:mode mode (or/c 'min 'max) 'min]
                         [#:strict? strict? boolean? #t]
                         [#:check-finite? check-finite? boolean? #t]
                         [#:stopping-threshold stopping-threshold (or/c #f rational?) #f]
                         [#:divergence-threshold divergence-threshold (or/c #f rational?) #f]
                         [#:check-on-train-epoch-end on-epoch-end (or/c 'auto boolean?) 'auto])
         early-stopping?]{
Lightning's @tt{EarlyStopping}, a @racket['monitor] callback. Each check reads
@racket[monitor] as @racket[run-metric] does and stops the fit at the first of: a
non-finite value, with @racket[#:check-finite?]; a value past
@racket[#:stopping-threshold]; a value past @racket[#:divergence-threshold] on
the wrong side; @racket[patience] checks in a row without an improvement of more
than @racket[min-delta]. Values compare in float32, as they are logged; a value
logged as a float64 tensor compares in float64, unless float32 holds it exactly.

With @racket[#:check-on-train-epoch-end] @racket[#t] it checks once an epoch, in
@tt{on-train-epoch-end}; with @racket[#f], after each validation loop, in
@tt{on-validation-end}. @racket['auto] is @racket[#t] when
@racket[#:check-val-every-n-epoch] is 1 and either @racket[#:val-check-interval]
is @racket[#f] or 1 or the fit has no validation, and otherwise @racket[#f]: a
fit without validation whose @racket[#:check-val-every-n-epoch] is above 1 is
never checked. Nor is the sanity check.

A key no loop has logged raises, or with @racket[#:strict?] @racket[#f] is passed
over. A key logged earlier and not since is checked again at its old value, which
is no improvement. The count, the best score and the patience are saved in a
checkpoint. A saved patience replaces the constructor's, with a warning when they
differ. Used in a second fit, it goes on from its old count, as in Lightning.

@examples[#:eval train-eval
(define-trainer Plateau (net)
  (define-init () (set! net (Linear 2 1)))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (_x _y) (log! 'val-loss 1.0)))
(define batches
  (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 2))
(define stop (early-stopping 'val-loss #:patience 2))
(define r (fit (Plateau) batches #:val batches #:max-epochs 10 #:logger #f
               #:callbacks (list stop)))
(run-epoch r)
(early-stopping-reason stop)]}

@deftogether[(@defproc[(early-stopping? [v any/c]) boolean?]
              @defproc[(early-stopping-best-score [cb early-stopping?]) (or/c #f flonum?)]
              @defproc[(early-stopping-wait-count [cb early-stopping?]) exact-nonnegative-integer?]
              @defproc[(early-stopping-stopped-epoch [cb early-stopping?])
                       (or/c #f exact-nonnegative-integer?)]
              @defproc[(early-stopping-reason [cb early-stopping?]) stop-reason/c]
              @defproc[(early-stopping-message [cb early-stopping?]) (or/c #f string?)])]{
The best score, @racket[#f] before the first improvement; the checks since it;
and the epoch, cause and text of the stop, @racket[#f] when it has not stopped a
fit. A resume or a second fit keeps them, so the stop may be an earlier fit's.}

@defproc[(timer [#:duration duration timer-duration/c #f]
                [#:interval interval interval/c 'step]
                [#:verbose? verbose? boolean? #t])
         timer?]{
Lightning's @tt{Timer}: stops the fit once training has run for
@racket[duration], in seconds or as @tt{"DD:HH:MM:SS"}, checking after each batch
or, with @racket[#:interval] @racket['epoch], each epoch. The time counts
validation, leaves out the sanity check, and carries over a resume; a second fit
starts again from 0. A resumed fit whose time is spent trains nothing. The
batches left in a stopped epoch are not trained, and a file
@racket[model-checkpoint] saves at that epoch's end resumes at the next epoch. Save with @racket[#:every-n-train-steps] to resume inside it.

@examples[#:eval train-eval
(run-global-step (fit (Plateau) batches #:max-epochs 10 #:logger #f
                      #:callbacks (list (timer #:duration 0))))]}

@deftogether[(@defproc[(timer? [v any/c]) boolean?]
              @defproc[(timer-time-elapsed [cb timer?]) (and/c real? (>=/c 0))]
              @defproc[(timer-time-remaining [cb timer?]) (or/c #f real?)])]{
Training time so far and time left, in seconds. The time left is negative past
the duration, and @racket[#f] without one.}

@defproc[(spike-guard [#:mode mode (or/c 'min 'max) 'min]
                      [#:window window exact-positive-integer? 10]
                      [#:warmup warmup exact-nonnegative-integer? 1]
                      [#:atol atol (or/c #f (and/c rational? (>=/c 0))) #f]
                      [#:rtol rtol (or/c #f (and/c rational? (>=/c 0))) 2.0]
                      [#:check-finite? check-finite? boolean? #t]
                      [#:max-consecutive-skips limit (or/c #f exact-positive-integer?) 10]
                      [#:dirpath dirpath (or/c #f path-string?) #f])
         spike-guard?]{
Drops the optimizer step of an accumulation window in which a loss spikes, with a
warning. A loss spikes when it is not finite, with @racket[#:check-finite?], or
when, after @racket[warmup] losses, it is worse than the last good loss and
differs from the mean of the last @racket[window] good losses by at least
@racket[atol] and by at least @racket[rtol] times that mean. By default that is
three times the mean. The fit raises at the @racket[limit]th window skipped in a
row. Lightning's @tt{SpikeDetection} uses the same test, but warms up again each
epoch, passes a non-finite loss during warm-up, and raises at the first spike.
The guard reads a window's losses to the host once, before its step. It needs
automatic optimization. The dropped window still counts as a step, its forward
passes have moved any running statistics, and a loss it logged stays in the
epoch's mean. A checkpoint saved before the window's step holds the counts from
before that window. Used in a second fit, the guard goes on from its old losses,
as in Lightning, and counts the windows skipped in a row from zero.

With @racket[#:dirpath], the first skip of each run of skips writes
@tt{spike-epoch=}@italic{E}@tt{-batch=}@italic{B}@tt{.ckpt} for
@racket[replay-spike]. @racket[load-from-checkpoint] reads the file;
@racket[fit] refuses it as a @racket[#:ckpt-path]. A name already taken gets
@tt{-v1}, @tt{-v2}, … Each file is a full checkpoint, and nothing limits their
number. A record that cannot be written gives a warning, and the window is still
skipped. During a window the guard holds its batches and a copy of every buffer.

@examples[#:eval train-eval
(define-trainer Scripted (net losses)
  (define-init (given) (set! net (Linear 2 1)) (set! losses given))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x _y)
    (+ (* 0.0 (sum (net x))) (list-ref losses (run-batch-index run)))))
(define four-batches
  (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 2))
(define guard (spike-guard))
(void (fit (Scripted '(1.0 1.0 50.0 1.0)) four-batches #:max-epochs 1 #:logger #f
           #:callbacks (list guard)))
(spike-guard-spikes guard)]}

@deftogether[(@defproc[(spike-guard? [v any/c]) boolean?]
              @defproc[(spike-guard-spikes [cb spike-guard?])
                       (listof (list/c exact-nonnegative-integer? exact-nonnegative-integer?
                                       flonum?))]
              @defproc[(spike-guard-last-record [cb spike-guard?]) (or/c #f string?)])]{
Each spike's epoch, batch index and loss, oldest first, and the last file written.}

@defproc[(replay-spike [trainer trainer?] [path path-string?]) (listof flonum?)]{
Runs the training step on each batch of a recorded window, under its random state,
precision and buffers, and returns the losses. It takes no step, restores the
caller's random state, and leaves the trainer's buffers as they were at the
window's start. The batches are recorded after the transfer hooks; one the
training step modifies in place is recorded modified. The step reads the recorded
epoch, step and limits, and an empty @racket[run-optimizers].

A replay can differ from the fit when:
@itemlist[
@item{a later callback's @tt{on-train-batch-start}, or the trainer's own, draws
random numbers;}
@item{a hook changes a buffer or a parameter between the window's batches;}
@item{the training step reads state that a hook sets only during a fit;}
@item{the trainer is not in the train or eval mode it was recorded in.}]

@examples[#:eval train-eval
(require (only-in racket/file delete-directory/files make-temporary-directory))
(define directory (make-temporary-directory "spike-~a"))
(define recorder (spike-guard #:dirpath directory))
(void (fit (Scripted '(1.0 1.0 50.0 1.0)) four-batches #:max-epochs 1 #:logger #f
           #:callbacks (list recorder)))
(define record (spike-guard-last-record recorder))
(replay-spike (load-from-checkpoint Scripted record) record)
(delete-directory/files directory)]}

@deftogether[(@defthing[stop-reason/c contract?]
              @defthing[timer-duration/c contract?])]{
Why @racket[early-stopping] stopped the fit: @racket['stopping-threshold],
@racket['divergence-threshold], @racket['patience-exhausted],
@racket['non-finite], or @racket[#f]; and what @racket[timer] takes as
@racket[#:duration].}
