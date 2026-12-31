#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Built-in layers and losses}

@defmodule[torch/nn #:link-target? #f]

The concrete layers and losses the library ships. @racket[define-layer],
the interface the layers implement, and the container forms are described
in @secref["Layers"]; the optimizers and learning-rate schedules that
train them are in @secref["optimizers"].

@section{Layer constructors}

Every layer is applied like a procedure, and is @racket[layer?].
@racket[Sequential], which composes them, is described with the other
container forms in @secref["Layers"].

@defproc[(Linear [in exact-positive-integer?] [out exact-positive-integer?]
                 [#:bias? bias? boolean? #t])
         layer?]{
The affine map @tt{xW@superscript{T} + b}, from @racket[in] features to
@racket[out]. Owns @racket["weight"] and @racket["bias"], initialized as
PyTorch's @tt{nn.Linear} initializes them. With @racket[#:bias?]
@racket[#f] it owns only @racket["weight"], as @tt{bias=False} does, and
draws the same weight.

@torch-examples[
(define fc (Linear 3 2))
(shape (fc (zeros 1 3)))
(map car (named-parameters fc))
]}

@defproc[(Conv2d [in exact-positive-integer?]
                 [out exact-positive-integer?]
                 [kernel (or/c exact-positive-integer?
                               (list/c exact-positive-integer?
                                       exact-positive-integer?))]
                 [#:stride stride (or/c exact-positive-integer?
                                        (list/c exact-positive-integer?
                                                exact-positive-integer?))
                           1]
                 [#:padding padding (or/c exact-nonnegative-integer?
                                          (list/c exact-nonnegative-integer?
                                                  exact-nonnegative-integer?))
                            0]
                 [#:bias? bias? boolean? #t])
         layer?]{
Two-dimensional convolution over a batch shaped @tt{[N, in, H, W]},
answering @tt{[N, out, H', W']} with the usual convolution arithmetic.
With @racket[#:bias?] @racket[#f] it owns only @racket["weight"], as
@tt{bias=False} does, and draws the same weight; a convolution a batch norm
follows needs no bias.

Each size is an integer for a square one, or a two-element list
@racket[(list height width)] for an asymmetric one, mirroring PyTorch's
@tt{nn.Conv2d(kernel_size=(3, 5))}.

@torch-examples[
(shape ((Conv2d 1 4 3) (zeros 1 1 8 8)))
]}

@defproc[(Dropout [#:p p (and/c real? (>=/c 0) (<=/c 1)) 0.5]) layer?]{
@racket[dropout] at @racket[p] while the layer is in training mode, and the
identity while it is evaluating (see @secref["Layers"]). Its application
takes @racket[dropout]'s optional @racket[#:generator].}

@defproc[(dropout [x tensor?]
                  [#:p p (and/c real? (>=/c 0) (<=/c 1)) 0.5]
                  [#:training? training? boolean? #t]
                  [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@tt{torch.nn.functional.dropout}: with @racket[training?], each element is
zeroed with probability @racket[p] and the rest scaled by
@tt{1/(1 - p)}; otherwise @racket[x] itself. The mask is drawn from
@racket[generator], else from @racket[(current-generator)], which must then
be on @racket[x]'s device, with @racket[x] floating point; with neither, from
the global stream, as libtorch's own dropout draws it.}

@section{Collecting parameters}

@defproc[(parameters [m layer?]) (listof tensor?)]{
Every parameter in the layer tree, depth first, each appearing once.}

@defproc[(named-parameters [m layer?] [prefix string? ""])
         (listof (cons/c string? tensor?))]{
As @racket[parameters], each paired with its dotted path through the tree
--- @racket["fc1.weight"] --- which is the name it carries in a
checkpoint.

@racket[prefix] is prepended verbatim, so a caller supplying one includes
its own separator: @racket["enc."] gives @racket["enc.fc1.weight"].

@torch-examples[
(map car (named-parameters (Sequential (Linear 2 2))))
]}

@defproc[(in-parameters [m layer?]) sequence?]{
@racket[parameters] as a sequence, one tensor at a time;
@tt{parameters()} in a Python @tt{for} loop.

@torch-examples[
(for/list ([p (in-parameters (Sequential (Linear 2 3)))])
  (shape p))
]}

@defproc[(in-named-parameters [m layer?]) sequence?]{
@racket[named-parameters] as a sequence of two values per parameter, its
dotted path and its tensor, so a @racket[for] clause can bind both
without taking a pair apart; @tt{named_parameters()} in a Python
@tt{for} loop.

@torch-examples[
(for/list ([(name p) (in-named-parameters (Sequential (Linear 2 3)))])
  (list name (shape p)))
]}

@defproc[(layer? [v any/c]) boolean?]{
Whether @racket[v] implements the layer interface.}

@section{Losses}

@deftogether[(@defproc[(mse-loss [input tensor?] [target tensor?]
                                 [#:reduction reduction (or/c 'none 'mean 'sum) 'mean])
                       tensor?]
              @defproc[(l1-loss [input tensor?] [target tensor?]
                                [#:reduction reduction (or/c 'none 'mean 'sum) 'mean])
                       tensor?]
              @defproc[(smooth-l1-loss [input tensor?] [target tensor?]
                                       [#:reduction reduction (or/c 'none 'mean 'sum) 'mean]
                                       [#:beta beta (>=/c 0) 1.0])
                       tensor?]
              @defproc[(huber-loss [input tensor?] [target tensor?]
                                   [#:reduction reduction (or/c 'none 'mean 'sum) 'mean]
                                   [#:delta delta (>/c 0) 1.0])
                       tensor?])]{
The squared error, the absolute error, and two that are squared near zero and
absolute beyond @racket[beta] or @racket[delta]; @racket[huber-loss] is
@racket[delta] times @racket[smooth-l1-loss] at the same width. @racket['none]
keeps one loss per element. The two shapes should be equal: others broadcast,
and the first time each loss sees them in a place it prints a warning on the
error port.

@torch-examples[
(define y (tensor '(1.0 2.0 3.0)))
(define target (tensor '(1.0 2.5 6.0)))
(mse-loss y target)
(mse-loss y target #:reduction 'none)
(smooth-l1-loss y target)
]}

@defproc[(kl-div [input tensor?] [target tensor?]
                 [#:reduction reduction (or/c 'none 'mean 'sum 'batchmean) 'mean]
                 [#:log-target? log-target? boolean? #f])
         tensor?]{
The Kullback-Leibler divergence of @racket[target], in probabilities, from
@racket[input], in log-probabilities. @racket[#:log-target? #t] takes logarithms
for both. Use @racket['batchmean], the divergence averaged over the first
dimension. @racket['mean], PyTorch's default, divides by the number of elements,
and its first use in a place prints a warning on the error port.

@torch-examples[
(kl-div (log-softmax (tensor '((0.0 1.0))) 1) (tensor '((0.5 0.5)))
        #:reduction 'batchmean)
]}

@defproc[(binary-cross-entropy [input tensor?] [target tensor?]
                               [#:weight weight (or/c tensor? #f) #f]
                               [#:reduction reduction (or/c 'none 'mean 'sum) 'mean])
         tensor?]{
The binary loss on probabilities, such as @racket[sigmoid] gives. Each logarithm
is at least -100. @racket[binary-cross-entropy-with-logits] is steadier.}

@defproc[(binary-cross-entropy-with-logits [logits tensor?] [targets tensor?]
                                           [#:weight weight (or/c tensor? #f) #f]
                                           [#:pos-weight pos-weight (or/c tensor? #f) #f]
                                           [#:reduction reduction
                                            (or/c 'none 'mean 'sum) 'mean])
         tensor?]{
The binary loss on raw logits of any shape against @racket[targets] of the
same shape holding zeros and ones --- the sigmoid folded in for numerical
stability, which is why a discriminator's head has no sigmoid of its own.
@racket[weight] scales each element and @racket[pos-weight] each positive.
@racket[logits] and @racket[targets] may differ in float dtype; outside autocast
the loss has the dtype of @racket[targets].}

@defproc[(cross-entropy [logits tensor?] [targets tensor?]
                        [#:weight weight (or/c tensor? #f) #f]
                        [#:ignore-index ignore-index
                         (integer-in (- (expt 2 63)) (sub1 (expt 2 63)))
                         -100]
                        [#:reduction reduction (or/c 'none 'mean 'sum) 'mean]
                        [#:label-smoothing label-smoothing (real-in 0 1) 0.0])
         tensor?]{
The classification loss on raw logits, of shape @tt{[N C]}, @tt{[C]} or
@tt{[N C d …]}. @racket[targets] is either the class of each, an int64 or uint8
tensor without the @tt{C} dimension, or a float tensor of class probabilities in
the logits' shape. Targets equal to @racket[ignore-index] count for nothing.
@racket[weight] has one entry per class, in the logits' dtype unless
@racket[targets] holds probabilities. @racket['mean] divides by the weights of
the targets, or by their number when they are probabilities.

@torch-examples[
(define logits (tensor '((1.0 2.0 3.0) (1.0 0.0 0.0))))
(cross-entropy logits (tensor '(2 0)))
(cross-entropy logits (tensor '((0.0 0.0 1.0) (0.5 0.5 0.0))))
(cross-entropy logits (tensor '(2 -100)) #:reduction 'sum)
]}

@defproc[(nll-loss [log-probs tensor?] [targets tensor?]
                   [#:weight weight (or/c tensor? #f) #f]
                   [#:reduction reduction (or/c 'none 'mean 'sum) 'mean]
                   [#:ignore-index ignore-index
                    (integer-in (- (expt 2 63)) (sub1 (expt 2 63)))
                    -100])
         tensor?]{
The negative log likelihood of the classes @racket[targets] under
@racket[log-probs], the output of @racket[log-softmax]: @racket[cross-entropy]
without the softmax. The shapes and options are @racket[cross-entropy]'s, but
for @racket[#:label-smoothing]; @racket[targets] holds classes, not
probabilities.}

@defproc[(ctc-loss [log-probs tensor?] [targets tensor?]
                   [#:input-lengths input-lengths
                    (non-empty-listof (integer-in 1 (sub1 (expt 2 63))))]
                   [#:target-lengths target-lengths
                    (non-empty-listof (integer-in 0 (sub1 (expt 2 63))))]
                   [#:blank blank (integer-in 0 (sub1 (expt 2 63))) 0]
                   [#:reduction reduction (or/c 'none 'mean 'sum) 'mean]
                   [#:zero-infinity? zero-infinity? boolean? #f])
         tensor?]{
Connectionist temporal classification: @racket[log-probs] is @tt{[T N C]}
log-softmaxed frames, @racket[targets] the @tt{[N S]} label sequences, and
the two length lists say how much of each is real. @racket['mean] divides each
loss by its target's length, then averages over the batch;
@racket[#:zero-infinity?] zeroes a loss that no alignment can reach rather than
propagating an infinity.

On MPS, a batch whose longest target has 512 or more labels is computed on
the CPU and its loss moved back to the device, because libtorch 2.14's MPS
kernel returns wrong gradients there. Gradients still reach
@racket[log-probs] on the device, and shorter targets stay on MPS. This is
a temporary workaround for an upstream bug, tracked in
@hyperlink["https://github.com/bkc39/rktorch/issues/258"]{#258}, and goes
once a libtorch release fixes the kernel.}

@section{More layers}

@defproc[(Conv1d [in exact-positive-integer?]
                 [out exact-positive-integer?]
                 [kernel (or/c exact-positive-integer?
                               (list/c exact-positive-integer?))]
                 [#:stride stride (or/c exact-positive-integer?
                                        (list/c exact-positive-integer?)) 1]
                 [#:padding padding (or/c exact-nonnegative-integer?
                                          (list/c exact-nonnegative-integer?)) 0]
                 [#:dilation dilation (or/c exact-positive-integer?
                                            (list/c exact-positive-integer?)) 1])
         layer?]{
One-dimensional convolution over an @tt{[N in L]} batch, answering
@tt{[N out L']}; the front end of a speech model runs this over
spectrogram frames.}

@defproc[(ConvTranspose2d [in exact-positive-integer?]
                          [out exact-positive-integer?]
                          [kernel (or/c exact-positive-integer?
                                        (list/c exact-positive-integer?
                                                exact-positive-integer?))]
                          [#:stride stride (or/c exact-positive-integer?
                                                 (list/c exact-positive-integer?
                                                         exact-positive-integer?))
                                    1]
                          [#:padding padding (or/c exact-nonnegative-integer?
                                                   (list/c exact-nonnegative-integer?
                                                           exact-nonnegative-integer?))
                                     0]
                          [#:output-padding output-padding
                           (or/c exact-nonnegative-integer?
                                 (list/c exact-nonnegative-integer?
                                         exact-nonnegative-integer?))
                           0]
                          [#:dilation dilation (or/c exact-positive-integer?
                                                     (list/c exact-positive-integer?
                                                             exact-positive-integer?))
                                      1]
                          [#:groups groups exact-positive-integer? 1]
                          [#:bias? bias? boolean? #t])
         layer?]{
The transposed convolution that upsamples, @tt{nn.ConvTranspose2d}: a
DCGAN generator is a stack of these from a latent vector up to an image.
@racket[output-padding] resolves the ambiguity in the output size that a
stride above one leaves. With @racket[#:bias?] @racket[#f] it owns only
@racket["weight"], as @tt{bias=False} does, and draws the same weight, as
for a @racket[Conv2d] a batch norm follows.}

@defproc[(MaxPool2d [kernel (or/c exact-positive-integer?
                                  (list/c exact-positive-integer?
                                          exact-positive-integer?))]
                    [#:stride stride (or/c #f exact-positive-integer?
                                           (list/c exact-positive-integer?
                                                   exact-positive-integer?))
                              #f]
                    [#:padding padding (or/c exact-nonnegative-integer?
                                             (list/c exact-nonnegative-integer?
                                                     exact-nonnegative-integer?))
                               0])
         layer?]{
The layer form of @racket[max-pool2d]; the stride defaults to the kernel
size. It owns no parameters.}

@deftogether[(@defproc[(AvgPool2d [kernel (or/c exact-positive-integer?
                                                (list/c exact-positive-integer?
                                                        exact-positive-integer?))]
                                  [#:stride stride
                                   (or/c #f exact-positive-integer?
                                         (list/c exact-positive-integer?
                                                 exact-positive-integer?))
                                   #f]
                                  [#:padding padding
                                   (or/c exact-nonnegative-integer?
                                         (list/c exact-nonnegative-integer?
                                                 exact-nonnegative-integer?))
                                   0]
                                  [#:ceil-mode? ceil-mode? boolean? #f]
                                  [#:count-include-pad? count-include-pad? boolean? #t]
                                  [#:divisor-override divisor-override
                                   (or/c #f exact-positive-integer?) #f])
                       avg-pool2d?]
              @defproc[(AdaptiveAvgPool2d
                        [output-size
                         (or/c exact-nonnegative-integer?
                               (list/c (or/c #f exact-nonnegative-integer?)
                                       (or/c #f exact-nonnegative-integer?)))])
                       adaptive-avg-pool2d?])]{
The layer forms of @racket[avg-pool2d] and @racket[adaptive-avg-pool2d]. They own
no parameters.

@torch-examples[(shape ((AdaptiveAvgPool2d '(1 #f)) (ones 2 3 4 5)))]}

@defproc[(Flatten [#:start-dim start-dim exact-integer? 1]
                  [#:end-dim end-dim exact-integer? -1])
         layer?]{
The layer form of @racket[flatten], merging the axes from
@racket[start-dim] on, so a batch of feature maps becomes a batch of
vectors on the way into a @racket[Linear] head. It owns no parameters.}

@defproc[(Embedding [count exact-positive-integer?] [dim exact-positive-integer?])
         layer?]{
A lookup table of @racket[count] rows of @racket[dim] features, normally
initialized; applied to an int64 tensor of indices it answers the rows,
with @racket[dim] appended to the input's shape. Tokens go in, vectors
come out.

@torch-examples[
(shape ((Embedding 10 4) (tensor '((1 2 3)))))
]}

@defproc[(LayerNorm [normalized-shape (or/c exact-positive-integer?
                                            (non-empty-listof exact-positive-integer?))]
                    [#:eps eps real? 1e-5]
                    [#:bias? bias? boolean? #t])
         layer?]{
Normalizes each input over its trailing @racket[normalized-shape]
dimensions to zero mean and unit variance, then scales and shifts by a
learned @racket["weight"] and @racket["bias"] of that shape; the
normalization inside a transformer block. With @racket[bias?]
@racket[#f] it only scales, and has no @racket["bias"], PyTorch's
@tt{bias=False}.}

@defproc[(GroupNorm [groups exact-positive-integer?]
                    [channels exact-positive-integer?]
                    [#:eps eps real? 1e-5])
         layer?]{
Normalizes an @tt{[N C H W]} batch within each of @racket[groups] groups
of channels, @racket[channels] divisible by @racket[groups]; the
normalization the diffusion UNet uses, independent of the batch size.}

@deftogether[(@defproc[(linear? [v any/c]) boolean?]
              @defproc[(conv2d? [v any/c]) boolean?]
              @defproc[(max-pool2d? [v any/c]) boolean?]
              @defproc[(avg-pool2d? [v any/c]) boolean?]
              @defproc[(adaptive-avg-pool2d? [v any/c]) boolean?]
              @defproc[(dropout? [v any/c]) boolean?]
              @defproc[(batch-norm1d? [v any/c]) boolean?]
              @defproc[(batch-norm2d? [v any/c]) boolean?])]{
The predicates, lowercase per Racket idiom where the constructors are
PascalCase per PyTorch's.}

@section{Initializers}

@tt{torch.nn.init}'s functions, which the constructors use to draw their
initial parameters, for a layer written with @racket[define-layer]. Each
answers a fresh float32 tensor on the default device and draws as its PyTorch
counterpart does, from the stream @secref["streams"] gives.

@defproc[(uniform-init [dims (listof exact-nonnegative-integer?)]
                       [low real?] [high real?]
                       [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@tt{nn.init.uniform_}: uniform on @tt{[low, high)}. @racket[low] is at most
@racket[high], both within float32's finite range and at most float32's
largest value apart.}

@defproc[(normal-init [dims (listof exact-nonnegative-integer?)]
                      [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@tt{nn.init.normal_} with mean 0 and std 1, the draw @racket[Embedding] makes.}

@defproc[(kaiming-uniform [dims (and/c (listof exact-nonnegative-integer?)
                                       (λ (dims) (>= (length dims) 2)))]
                          [#:a a (and/c real? (not/c nan?)
                                         (λ (a) (or (infinite? a)
                                                    (not (infinite? (sqr a))))))
                              (sqrt 5.0)]
                          [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@tt{nn.init.kaiming_uniform_} with the bound PyTorch's @tt{nn.Linear} and
@tt{nn.Conv2d} use by default, the fan-in read from @racket[dims]. Dims
holding a 0 answer zeros and draw nothing.
@torch-examples[
(kaiming-uniform '(2 3) #:generator (make-generator 0))]}

@defproc[(trunc-normal-init [dims (listof exact-nonnegative-integer?)]
                            [#:mean mean real? 0.0]
                            [#:std std (and/c real? positive?) 1.0]
                            [#:a a real? -2.0]
                            [#:b b real? 2.0]
                            [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@tt{nn.init.trunc_normal_}: a normal of @racket[mean] and @racket[std]
truncated to @tt{[a, b]}, which are absolute bounds, not multiples of
@racket[std]. @racket[a] must be below @racket[b]. It draws as PyTorch
2.14 does, bit for bit, so a seed gives its values: a normal redrawn where
it falls outside @tt{[a, b]} when that interval holds more than 0.3 of the
mass, otherwise uniform candidates on @tt{[a, b]} accepted by the density,
for which @racket[a] and @racket[b] keep @racket[uniform-init]'s bounds.

@torch-examples[
(manual-seed! 0)
(trunc-normal-init '(2 3) #:std 0.02 #:a -0.01 #:b 0.01)]}
