#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Automatic differentiation}

@defmodule[torch #:link-target? #f]

Operations on a tensor marked with @racket[requires-grad!] are recorded, so
that @racket[backward!] can walk the record and accumulate derivatives into
the tensors that fed the result.

@section{Marking and reading}

@defproc[(requires-grad! [t tensor?] [on? boolean? #t]) tensor?]{
Marks @racket[t] as one to track, or stops tracking it when @racket[on?] is
@racket[#f]. Answers @racket[t].

@torch-examples[
(requires-grad? (requires-grad! (tensor '(2.0 3.0))))
]}

@defproc[(requires-grad? [t tensor?]) boolean?]{
Whether @racket[t] is tracked.}

@defproc[(grad-fn [t tensor?]) (or/c string? #f)]{
The name of the operation that made @racket[t], as PyTorch's
@tt{t.grad_fn.name()} gives it. It is @racket[#f] where PyTorch's
@tt{t.grad_fn} is @tt{None}: for a leaf, and for a result with no gradient
recorded. The digit that ends a name tells an operation's overloads apart,
and an operation on a number can be another overload here:
@racket[(* x 2)] is @racket["MulBackward1"], and PyTorch's @tt{x * 2} is
@racket["MulBackward0"].

@torch-examples[
(define x (tensor '(1.0 2.0) #:requires-grad? #t))
(grad-fn (* x x))
(grad-fn x)
]}

@defproc[(grad [t tensor?]) tensor?]{
The gradient accumulated into @racket[t]. Raises if none has been
accumulated --- because no backward pass has run, or because @racket[t] is
not a tracked leaf. Use @racket[has-grad?] to ask first, or
@racket[maybe-grad] to get @racket[#f] instead of an exception.

@torch-examples[
(define x (requires-grad! (tensor '(2.0 3.0))))
(backward! (sum (* x x)))
(grad x)
]}

@defproc[(has-grad? [t tensor?]) boolean?]{
Whether a gradient has been accumulated into @racket[t].}

@defproc[(maybe-grad [t tensor?]) (or/c tensor? #f)]{
As @racket[grad], answering @racket[#f] where @racket[grad] would raise.}

@section{The backward pass}

@defproc[(backward! [t tensor?] [gradient (or/c tensor? #f) #f]
                    [#:retain-graph? retain-graph? boolean? #f]) void?]{
Differentiates @racket[t] with respect to every tracked tensor that
contributed to it, accumulating each derivative into that tensor's gradient.
A @racket[t] of more than one element needs @racket[gradient], a tensor of the
same shape: each tracked tensor accumulates the gradient of
@racket[(sum (* t gradient))], with @racket[gradient] held constant.
@racket[gradient] may become the storage of a leaf's gradient, which later
passes add to in place, so pass a fresh one each time.

@torch-examples[
(define x (tensor '(1.0 2.0) #:requires-grad? #t))
(backward! (* x x) (tensor '(1.0 10.0)))
(grad x)
]

The graph is freed as it is walked. @racket[#:retain-graph? #t] keeps it for
another pass, and then @racket[backward!] does not collect.

Gradients @emph{accumulate} rather than replace, which is what makes
gradient accumulation across several batches possible --- and is why a
training loop drops them every step, with
@racket[zero-grads!].

The end of @racket[backward!] is the trough of a training step, so when
enough native memory has built up since the last one it runs a full
collection before returning, which can take a few hundred milliseconds.
@racket[native-collect-at-troughs] turns that off.}

@section{Turning tracking off}

@defform[(with-no-grad body ...+)]{
Evaluates @racket[body] with recording disabled, answering the last
result. Use it around evaluation, metrics, and in-place parameter updates
--- anywhere the result is not something to differentiate.

@torch-examples[
(grad-enabled?)
(with-no-grad (grad-enabled?))
]}

@defproc[(grad-enabled?) boolean?]{
Whether operations are currently being recorded.}

@defproc[(detach [t tensor?]) tensor?]{
A tensor sharing @racket[t]'s storage but carrying no history, so it is a
leaf of any later backward pass.}

@defproc[(copy! [t tensor?] [source tensor?]) void?]{
Writes @racket[source]'s values into @racket[t] in place, broadcasting
@racket[source] to @racket[t]'s shape and converting it to @racket[t]'s
dtype and device; @tt{t.copy_(source)}. Inside @racket[with-no-grad] it
updates a leaf that requires a gradient, such as the image a style
transfer optimises, without recording the write. When both tensors are sparse
gradients and their sizes differ, PyTorch resizes @racket[t] instead, and
@racket[shape] still answers its old size.

@torch-examples[
(define x (zeros 3))
(copy! x (tensor '(1.0 2.0 3.0)))
(tensor->list x)
]}

@defproc[(lerp! [t tensor?] [end tensor?] [weight tensor?]) void?]{
Moves @racket[t] toward @racket[end] in place, by the fraction
@racket[weight] of the distance; @tt{t.lerp_(end, weight)}. Under
@racket[with-no-grad] it keeps a running average of a parameter.

@torch-examples[
(define average (tensor '(0.0 10.0)))
(lerp! average (tensor '(4.0 2.0)) (tensor 0.25))
(tensor->list average)
]}
