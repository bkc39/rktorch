#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Recurrent layers}

@defmodule[torch/nn #:link-target? #f]

@deftogether[(@defproc[(LSTM [input-size exact-positive-integer?]
                             [hidden-size exact-positive-integer?]
                             [#:num-layers num-layers exact-positive-integer? 1]
                             [#:bias? bias? boolean? #t]
                             [#:batch-first? batch-first? boolean? #f]
                             [#:dropout dropout (and/c real? (>=/c 0) (<=/c 1)) 0.0]
                             [#:bidirectional? bidirectional? boolean? #f])
                       lstm?]
              @defproc[(GRU [input-size exact-positive-integer?]
                            [hidden-size exact-positive-integer?]
                            [#:num-layers num-layers exact-positive-integer? 1]
                            [#:bias? bias? boolean? #t]
                            [#:batch-first? batch-first? boolean? #f]
                            [#:dropout dropout (and/c real? (>=/c 0) (<=/c 1)) 0.0]
                            [#:bidirectional? bidirectional? boolean? #f])
                       gru?]
              @defproc[(RNN [input-size exact-positive-integer?]
                            [hidden-size exact-positive-integer?]
                            [#:num-layers num-layers exact-positive-integer? 1]
                            [#:nonlinearity nonlinearity (or/c 'tanh 'relu) 'tanh]
                            [#:bias? bias? boolean? #t]
                            [#:batch-first? batch-first? boolean? #f]
                            [#:dropout dropout (and/c real? (>=/c 0) (<=/c 1)) 0.0]
                            [#:bidirectional? bidirectional? boolean? #f])
                       rnn?])]{
Multi-layer recurrences over a whole sequence in one call, PyTorch's
@tt{nn.LSTM}, @tt{nn.GRU} and @tt{nn.RNN}, run by cudnn on CUDA.
@racket[RNN] is the plain recurrence, @tt{h = tanh(W x + U h + b)}, or
@racket[relu] in place of @tt{tanh} with @racket[#:nonlinearity 'relu]. It
has one state, as a @racket[GRU] does. The input has rank three: @tt{[T, N, input-size]}, or @tt{[N, T, input-size]} when
@racket[batch-first?]. Applying a layer answers the output and the final
state as values:

@racketblock[
(define-values (output h-n c-n) (lstm x))
(define-values (output h-n) (gru x))
]

@racket[output] holds the top layer's hidden state at every step,
@tt{hidden-size} wide, or twice that when @racket[bidirectional?]. Each
state has shape @tt{[num-layers × directions, N, hidden-size]} whatever
@racket[batch-first?] says. The initial state is zero unless it follows
the input, @racket[(lstm x h-0 c-0)] or @racket[(gru x h-0)]; a state of
another shape, or an input of another width, raises
@racket[exn:fail:contract]. On a
unidirectional layer, feeding one call's final state to the next continues
the sequence, which is how a decoder steps one token at a time; a
@racket[bidirectional?] layer has no such continuation, since its backward
direction reads each call's input from the end.

@racket[dropout] applies between layers, never after the last, and only in
training mode; @racket[eval!] turns it off.

The parameters carry PyTorch's names and order, @tt{weight_ih_l0},
@tt{weight_hh_l0}, @tt{bias_ih_l0}, @tt{bias_hh_l0}, then
@tt{_l1} and so on, each direction's @tt{_reverse} twins following it, so
@racket[load-state!] reads a checkpoint written from @tt{nn.LSTM}. They
are drawn as @tt{reset_parameters} draws them, uniform within
@tt{1/sqrt(hidden-size)}: under one seed a layer starts from PyTorch's
values.

On a CUDA device a call packs the weights into the single buffer cudnn
wants whenever they are not already there: the first call, and the first
after anything gave them new storage, a move with @racket[to] or a round
trip through the CPU included. A call checks this by the weights' storage
addresses, so a layer that has not moved pays no more than taking its
lock and reading them.
The parameters stay the same tensors, so an optimizer built before or
after sees them alike.

Threads may forward one layer at once: each call checks the weights
under a lock on those weights, so the first to find them unpacked packs
them while the others forwarding that layer wait, and they then find them
packed; layers with other weights, a @racket[layer-copy] among them, do not
wait. Moving a layer while
another thread forwards it is a race on its parameters, as it is in
PyTorch, and the forward may fail; the next call after the move still
packs the weights, since a move during packing leaves nothing recorded.

The input's dtype has to be the layer's. On the CPU a mismatch reaches
oneDNN, which is chosen on the input's dtype and then reads the weights,
and raises @tt{get_mkldnn_dtype: unsupported data type} rather than the
usual mismatch message; move the input with @racket[to] as well.

Unbatched rank-two inputs, projections (@tt{proj_size}) and packed
sequences are not supported.
}

@deftogether[(@defproc[(lstm? [v any/c]) boolean?]
              @defproc[(gru? [v any/c]) boolean?]
              @defproc[(rnn? [v any/c]) boolean?])]{
Whether @racket[v] was built by @racket[LSTM], by @racket[GRU] or by
@racket[RNN].
}

@defproc[(clip-grad-norm! [params (listof tensor?)]
                          [max-norm (and/c real? (>=/c 0))]
                          [#:norm-type norm-type (and/c real? (not/c nan?)) 2.0]
                          [#:error-if-nonfinite? error-if-nonfinite? boolean? #f]
                          [#:foreach? foreach? boolean? #t])
         tensor?]{
Scales the gradients of @racket[params] in place so that their joint norm,
taken over all of them as one vector, is at most
@racket[max-norm], and answers the norm they had before, as PyTorch's
@tt{clip_grad_norm_}. Gradients already within the bound are left as they
are, and parameters without a gradient are skipped; a bound of zero zeroes
every gradient. It belongs between
the backward pass and the optimizer step:

@racketblock[
(zero-grads! opt)
(backward! loss)
(clip-grad-norm! (parameters net) 5.0)
(step! opt)
]

Recurrent networks need it because a gradient carried back through many
steps can grow without bound. The scale never leaves the device, so
clipping does not wait on the GPU; reading the returned norm does.

@racket[norm-type] is the p of the norm, @racket[+inf.0] for the largest
magnitude, as @tt{norm_type}. The gradients are grouped by device and dtype
and each group is reduced and scaled in one native call, @tt{foreach=True};
@racket[#:foreach? #f] goes one gradient at a time, with the same bits on the
CPU. With @racket[error-if-nonfinite?], a non-finite norm raises before any
gradient changes, which reads the norm to the host. The gradients are
assumed not to require grad themselves, as after @racket[backward!].

@torch-examples[
(manual-seed! 0)
(define net (Sequential (Linear 3 2) relu (Linear 2 1)))
(~> (randn 4 3) net sum backward!)
(item (clip-grad-norm! (parameters net) 0.5))
(item (clip-grad-norm! (parameters net) 0.5 #:norm-type +inf.0))
]
}

@defproc[(clip-grad-value! [params (listof tensor?)]
                           [clip-value (and/c real? (>=/c 0))]
                           [#:foreach? foreach? boolean? #t])
         void?]{
Clamps every gradient of @racket[params] into
[@racket[(- clip-value)], @racket[clip-value]] in place, @tt{clip_grad_value_}.
The gradients are assumed not to require grad themselves.

@torch-examples[
(manual-seed! 0)
(define net (Sequential (Linear 3 2) relu (Linear 2 1)))
(~> (randn 64 3) net sum backward!)
(clip-grad-value! (parameters net) 0.25)
(for/list ([p (in-list (parameters net))])
  (~> p grad abs max item))
]
}
