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

@deftogether[(@defthing[stop-reason/c contract?]
              @defthing[timer-duration/c contract?])]{
Why @racket[early-stopping] stopped the fit: @racket['stopping-threshold],
@racket['divergence-threshold], @racket['patience-exhausted],
@racket['non-finite], or @racket[#f]; and what @racket[timer] takes as
@racket[#:duration].}
