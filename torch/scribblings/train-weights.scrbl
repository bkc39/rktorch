#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title[#:tag "train-weights"]{Averaging the weights}

@defproc[(ema-weight-averaging
          [#:decay decay (or/c (real-in 0 1)
                               (-> exact-nonnegative-integer? (real-in 0 1))) 0.999]
          [#:use-buffers? use-buffers? boolean? #t]
          [#:update-every-n-steps every exact-positive-integer? 1]
          [#:update-starting-at-step start (or/c #f exact-nonnegative-integer?) #f])
         ema-weight-averaging?]{
Lightning's @tt{EMAWeightAveraging}: an exponential moving average of the
trainer's parameters and buffers, updated after an optimizer step. Validation
runs with the averaged weights and training goes on with its own; when the fit
ends the trainer holds the average. The first update copies the weights, and
until then validation uses the trainer's own. @racket[decay] may be a function of
the zero-based step. Updates are limited to the zero-based steps that are multiples
of @racket[every], from @racket[start] on. With @racket[use-buffers?] @racket[#f]
the buffers are copied rather than averaged, as integer buffers always are; one that
shares a parameter's storage is averaged with it. What validation writes to a
buffer stays in the average, and the training weights come back without it, as in
Lightning. With gradient accumulation it
updates once per window, and with several optimizers once per batch.

A checkpoint holds the average as its model and the training weights beside it, so
a resumed fit goes on exactly, and the best checkpoint by a metric logged in
validation is the model that was scored. A metric logged in training, or in
@tt{on-train-epoch-end} as @racket[probe-evaluator]'s are, scores the training
weights instead. If validation raises or is broken, the training weights are put
back. Unlike Lightning's, a fit too short for one update keeps its trained weights,
a finished fit resumed from its file ends on the average again, and a callback used
in a second fit starts a new average. For a hand-written loop see @racket[ema].

@examples[#:eval train-eval
(define-trainer Smoothed (net)
  (define-init () (set! net (Linear 2 1)))
  (define-optimizers (sgd (parameters net) #:lr 0.1))
  (define-training-step (x y) (mse-loss (net x) y))
  (define-validation-step (x y) (log! 'val-loss (mse-loss (net x) y))))
(define pairs
  (dataloader (tensor-dataset (randn 8 2) (randn 8 1)) #:batch-size 2))
(define averaging (ema-weight-averaging #:decay 0.9))
(define averaged-run
  (fit (Smoothed) pairs #:val pairs #:max-epochs 3 #:logger #f
       #:callbacks (list averaging)))
(ema-weight-averaging-n-averaged averaging)
(define fit-loss (run-metric averaged-run 'val-loss))
(define scored-again (validate (run-trainer averaged-run) pairs #:logger #f))
(= fit-loss (run-metric scored-again 'val-loss))]}

@deftogether[(@defproc[(ema-weight-averaging? [v any/c]) boolean?]
              @defproc[(ema-weight-averaging-n-averaged [cb ema-weight-averaging?])
                       exact-nonnegative-integer?])]{
Recognizes the callback, and the number of updates so far in this fit.}
