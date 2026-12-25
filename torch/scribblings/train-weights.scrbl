#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title[#:tag "train-weights"]{Averaging and finetuning}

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

@defproc[(backbone-finetuning
          [#:backbone backbone (-> trainer? (or/c #f layer? (non-empty-listof layer?)))
                      @#,elem{the child named @tt{backbone}}]
          [#:unfreeze-backbone-at-epoch at exact-nonnegative-integer? 10]
          [#:lambda-func lambda-func (-> exact-nonnegative-integer? (>=/c 0))
                         @#,elem{always @racket[2.0]}]
          [#:backbone-initial-ratio-lr ratio (>=/c 0) 0.1]
          [#:backbone-initial-lr initial (or/c #f (>=/c 0)) #f]
          [#:should-align? align? boolean? #t]
          [#:train-bn? train-bn? boolean? #t]
          [#:optimizer index exact-nonnegative-integer? 0])
         callback?]{
Lightning's @tt{BackboneFinetuning}: trains the head alone, then the whole
network. The backbone is frozen before @racket[define-optimizers] runs, so build
the optimizer from the parameters that require a gradient. At the start of epoch
@racket[at] the backbone joins the optimizer with @racket[add-param-group!], at
@racket[initial] or @racket[ratio] times the first group's rate. Each later epoch
multiplies its rate by @racket[(lambda-func (+ epoch 1))], up to the first group's
rate with @racket[align?]. List it before callbacks that read or set rates at an
epoch's start, as @racket[hparam-monitor] does.

Only the optimizer @racket[index] picks from @racket[run-optimizers] gets the
backbone, where Lightning adds it to every one. @racket[add-param-group!] says which
schedules on that optimizer raise once the backbone has joined; one that holds such a
schedule raises with it.

Batch norms train throughout; with @racket[train-bn?] @racket[#f] they stay frozen
for the whole fit and normalize by their running statistics, where Lightning's
train all the same. The exception is a hook that calls @racket[train!] after this
callback's @racket[on-train-batch-start], as the trainer's own can: that batch
updates the statistics. When training ends they get back the modes they had before the
fit, so set other modes in the @tt{on-fit-end} of a callback listed after this one. As
in Lightning, unfreezing also unfreezes parameters frozen
before the fit, and afterwards @racket[requires-grad?] stays as the fit left it: a
backbone the fit did not reach is still frozen. Unlike Lightning's, a resumed fit
goes on from the same groups and rates, and a fit where any optimizer already
holds the frozen backbone is refused.

@examples[#:eval train-eval
(define-trainer Finetuned (backbone head)
  (define-init ()
    (set! backbone (Linear 2 4))
    (set! head (Linear 4 1)))
  (define-optimizers
    (sgd (~> run run-trainer parameters (filter requires-grad? _)) #:lr 0.1))
  (define-training-step (x y) (~> x backbone head (mse-loss y)))
  (define-hook (on-train-epoch-start)
    (define opt (car (run-optimizers run)))
    (displayln (for/list ([i (param-group-count opt)]) (learning-rate opt #:group i)))))
(void (fit (Finetuned) pairs #:max-epochs 4 #:logger #f
           #:callbacks (list (backbone-finetuning #:unfreeze-backbone-at-epoch 1))))]}

@defproc[(backbone-finetuning? [v any/c]) boolean?]{Recognizes the callback.}
