#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels
          (for-label (only-in torch/data/loader dataloader define-dataset)
                     (only-in torch/generated
                              foreach-lerp-scalar! linalg-vector-norm mean-dim)))

@title{Operations on tensors}

@defmodule[torch #:link-target? #f]

@section{Shape}

@defproc[(reshape [t tensor?] [dim exact-integer?] ...) tensor?]{
A view of @racket[t] with the given shape, which must have the same number
of elements. One dimension may be @racket[-1], and is solved for.

@torch-examples[
(reshape (arange 6) 2 3)
(shape (reshape (arange 6) -1 3))
]}

@defproc[(transpose [t tensor?] [dim1 exact-integer?] [dim2 exact-integer?])
         tensor?]{
A view with the two named axes exchanged.

@torch-examples[(shape (transpose (zeros 2 3) 0 1))]}

@defidform[t]{
A terse alias for @racket[transpose], taking the same three arguments. See
also @racket[T], which reverses every axis.}

@defproc[(T [x tensor?]) tensor?]{
A view with every dimension in reverse order, matching Python's @tt{x.T}. A
matrix of shape @tt{[M, N]} becomes @tt{[N, M]}; a tensor of shape
@tt{[B, H, S, D]} becomes @tt{[D, S, H, B]}. Scalars and vectors keep their
shapes. Storage is shared with @racket[x], and gradients propagate through
the view.

@torch-examples[
(T (tensor '((1 2 3) (4 5 6))))
]

For batched attention keys, @racket[(transpose keys -2 -1)] swaps only the
last two dimensions, as Python's @tt{keys.mT} does, where @racket[T]
reverses every axis. PyTorch deprecates @tt{.T} for tensors whose rank is
not two; @racket[T] supports every rank without a warning.}

@defproc[(flip [t tensor?]
               [dims (or/c exact-integer? (non-empty-listof exact-integer?))])
         tensor?]{
A copy of @racket[t] with its entries in reverse order along each axis in
@racket[dims], which count from the end when negative; @tt{torch.flip}.

@torch-examples[(flip (tensor '((1 2 3) (4 5 6))) 1)]}

@section{Arithmetic}

@defproc[(mul [a (or/c tensor? real?)]
              [b (if (tensor? a) (or/c tensor? real?) tensor?)])
         tensor?]{
Elementwise product. A real operand broadcasts across the tensor; at least
one of the two must be a tensor.

A scalar crosses the FFI boundary as a C double, so an integer tensor
combined with an integer scalar comes back @racket['float32] where PyTorch
would keep the integer dtype.

@torch-examples[(tensor->list (mul (tensor '(1.0 2.0)) 3.0))]}

@deftogether[(@defproc[(add [a (or/c tensor? real?)]
                            [b (if (tensor? a) (or/c tensor? real?) tensor?)])
                       tensor?]
              @defproc[(sub [a (or/c tensor? real?)]
                            [b (if (tensor? a) (or/c tensor? real?) tensor?)])
                       tensor?])]{
Elementwise sum and difference, with the same broadcasting, dtype and
at-least-one-tensor rules as @racket[mul]. @racket[+] and @racket[-] are
the operator spellings.

@torch-examples[
(add (tensor '(1.0 2.0)) 10)
(sub 10 (tensor '(1.0 2.0)))
]}

@defproc[(div [a (or/c tensor? real?)]
              [b (if (tensor? a) (or/c tensor? real?) tensor?)])
         tensor?]{
Elementwise quotient, with the same broadcasting, dtype and
at-least-one-tensor rules as @racket[mul]; a real over a tensor divides it
by each entry. @racket[/] is the operator spelling.

@torch-examples[
(tensor->list (div (tensor '(2.0 4.0)) 2))
(tensor->list (div 1 (tensor '(2.0 4.0))))
]}

@defproc[(clamp [t tensor?]
                [#:min min (or/c real? #f) #f]
                [#:max max (or/c real? #f) #f])
         tensor?]{
@racket[t] with every entry below @racket[min] raised to it and every entry
above @racket[max] lowered to it; @tt{torch.clamp}. At least one bound must
be given.

@torch-examples[
(tensor->list (clamp (tensor '(-1.0 0.5 2.0)) #:min 0.0 #:max 1.0))
]}

@deftogether[(@defproc[(maximum [a tensor?] [b tensor?]) tensor?]
              @defproc[(minimum [a tensor?] [b tensor?]) tensor?])]{
The elementwise larger and smaller of two tensors, which broadcast and
promote to a common dtype; @tt{torch.maximum} and @tt{torch.minimum}. A NaN
in either operand gives NaN.

@torch-examples[
(tensor->list (maximum (tensor '((0.0) (2.0))) (tensor '(-1.0 1.0 3.0))))
(tensor->list (minimum (tensor '(1 5)) (tensor '(2.5 +nan.0))))
]}

@defproc[(matmul [a tensor?] [b tensor?]) tensor?]{
Matrix product, following PyTorch's @tt{torch.matmul} broadcasting rules.

@torch-examples[
(matmul (tensor '((1.0 2.0) (3.0 4.0))) (tensor '((1.0 0.0) (0.0 1.0))))
]}

@defidform[|@|]{
The operator spelling of @racket[matmul], like Python's @tt{a @"@" b}.
Scribble reserves bare @litchar["@"], so it appears here as
@racket[|@|]; in ordinary code it is written @litchar["@"].}

@section{Threading}

@deftogether[(@defidform[~>] @defidform[~>>]
              @defidform[lambda~>] @defidform[lambda~>>])]{
Re-exported from the @hyperlink["https://docs.racket-lang.org/threading/"]{
@tt{threading}} library, so they are in scope with @racketmodname[torch]
and need no separate import.

@torch-examples[(~> (arange 6) (reshape 2 3) sum item)]}

@section{Elementwise functions}

@defproc[(relu [t tensor?]) tensor?]{
The rectifier, @tt{max(0, x)} elementwise.

@torch-examples[(relu (tensor '(-1.0 0.0 2.0)))]}

@section{Reductions}

@defproc[(sum [t tensor?]) tensor?]{
Adds every element, answering a one-element tensor. Use @racket[item] to
get a Racket number back.

@torch-examples[(sum (tensor '((1.0 2.0) (3.0 4.0))))]}

@defproc[(mean [t tensor?]) tensor?]{
The arithmetic mean of every element, as a one-element tensor.

@torch-examples[(mean (tensor '(1.0 2.0 3.0)))]}

@margin-note{Neither takes an axis argument yet: both are whole-tensor
reductions, where PyTorch's @tt{sum} and @tt{mean} accept a @tt{dim}.}

@defidform[Σ]{
A terse alias for @racket[sum].

@torch-examples[(item (Σ (tensor '(1 2 3))))]}

@defproc[(argmax [t tensor?]
                 [dim (or/c exact-integer? #f) #f]
                 [#:keepdim keepdim boolean? #f])
         tensor?]{
The index of the largest element: over the flattened tensor without
@racket[dim], or along @racket[dim], where @racket[#:keepdim] keeps that
axis with length one. An int64 tensor.

@torch-examples[
(argmax (tensor '((1.0 9.0 3.0) (7.0 2.0 4.0))) 1)
]}

@section{Comparison}

Each answers a @racket['bool] tensor, elementwise, the second operand a
tensor or a real that broadcasts. The mask feeds @racket[where],
@racket[masked-fill], or a @racket[sum] that counts the hits.

@deftogether[(@defproc[(eq [a tensor?] [b (or/c tensor? real?)]) tensor?]
              @defproc[(ne [a tensor?] [b (or/c tensor? real?)]) tensor?]
              @defproc[(lt [a tensor?] [b (or/c tensor? real?)]) tensor?]
              @defproc[(le [a tensor?] [b (or/c tensor? real?)]) tensor?]
              @defproc[(gt [a tensor?] [b (or/c tensor? real?)]) tensor?]
              @defproc[(ge [a tensor?] [b (or/c tensor? real?)]) tensor?])]{
Equal, not equal, less than, less than or equal, greater than, greater
than or equal. Write the last four as @racket[<], @racket[<=], @racket[>]
and @racket[>=], which dispatch to them.

@torch-examples[
(eq (tensor '(1 2 3)) 2)
(item (sum (>= (tensor '(1 2 3)) 2)))
]}

@section{Selection}

@defproc[(narrow [t tensor?] [dim exact-integer?]
                 [start exact-integer?] [len exact-positive-integer?])
         tensor?]{
A view of @racket[len] entries along @racket[dim] starting at
@racket[start]: the slice @tt{t[start:start+len]} on that axis, sharing
storage.

@torch-examples[(narrow (arange 6) 0 2 3)]}

@defproc[(select [t tensor?] [dim exact-integer?] [index exact-integer?])
         tensor?]{
The slice of @racket[t] at @racket[index] along @racket[dim], a view with
that dimension removed; @tt{torch.select}, and @tt{t[i]} along the first
dimension. A negative @racket[index] counts from the end.

@torch-examples[(select (tensor '((1 2) (3 4))) 0 1)]}

@defform[(ref t spec ...)
         #:grammar
         ([spec index-expr
                (code:line :)
                (code:line ..)
                (code:line _)
                (: stop)
                (: start stop)
                (: start stop step)
                (:~ start)
                (:~ start step)])]{
Python's indexing and slicing, one @racket[spec] per axis: an integer
index, @racket[:] for a whole axis, @racket[(: start stop step)] for a
slice with @racket[_] leaving an end open, @racket[(:~ start)] for a slice
to the end, and @racket[..] for however many whole axes lie between. Fully
indexed, it answers the element as a number or boolean; otherwise a view.
The tokens are matched by name, so they need no import.

@torch-examples[
(ref (tensor '((1 2 3) (4 5 6))) 1 2)
(ref (tensor '((1 2 3) (4 5 6))) : (: 1 3))
]}

@defform[(ref! t value spec ...)]{
Writes @racket[value], a tensor or a real, into the selection @racket[spec ...]
names, in place.}

@defproc[(index-select [t tensor?] [dim exact-integer?] [indices tensor?])
         tensor?]{
The slices at each of @racket[indices], an int64 vector, along
@racket[dim], gathered into a new tensor in that order.

@torch-examples[(index-select (arange 5) 0 (tensor '(4 0)))]}

@defproc*[([(take [t tensor?] [indices (or/c tensor? (listof exact-integer?)
                                             (vectorof exact-integer?))])
            tensor?]
           [(take [lst list?] [n exact-nonnegative-integer?]) list?])]{
On a tensor, the elements at @racket[indices] into the flattened tensor,
as @tt{torch.take}. On a list, @racketmodname[racket/list]'s first-@racket[n]
elements, so requiring @racketmodname[torch] does not break list code.}

@defproc*[([(where [c tensor?]) (listof tensor?)]
           [(where [c tensor?] [a (or/c tensor? real?)] [b (or/c tensor? real?)])
            tensor?])]{
With three arguments, @racket[a] where the @racket['bool] tensor
@racket[c] holds and @racket[b] elsewhere, broadcasting all three. With
one, the indices where @racket[c] holds, one int64 tensor per dimension.

@torch-examples[
(where (eq (tensor '(1 0 1)) 1) (tensor '(1 2 3)) 0)
]}

@defproc[(masked-fill [t tensor?] [mask tensor?] [value real?]) tensor?]{
A copy of @racket[t] with @racket[value] wherever the @racket['bool]
@racket[mask] holds. The causal mask of an attention block is
@racket[(masked-fill scores (eq (tril (ones n n)) 0) -inf.0)].}

@defproc[(tril [t tensor?] [diagonal exact-integer? 0]) tensor?]{
The lower triangle of a matrix, or of each matrix in a batch, with the
rest zeroed; @racket[diagonal] shifts the boundary up or down.

@torch-examples[(tril (ones 3 3))]}

@section{Joining and reshaping}

@deftogether[(@defproc[(cat [ts (non-empty-listof tensor?)] [dim exact-integer? 0])
                       tensor?]
              @defproc[(stack [ts (non-empty-listof tensor?)] [dim exact-integer? 0])
                       tensor?])]{
@racket[cat] joins tensors along an existing axis; @racket[stack] joins
them along a new one, so every input must have the same shape.

@torch-examples[
(cat (list (tensor '(1 2)) (tensor '(3))))
(stack (list (tensor '(1 2)) (tensor '(3 4))))
]}

@defproc[(unsqueeze [t tensor?] [dim exact-integer?]) tensor?]{
A view of @racket[t] with a new dimension of size one inserted at
@racket[dim], which counts from the end when negative; @tt{torch.unsqueeze}.
It is how one image becomes a batch of one.

@torch-examples[(shape (unsqueeze (arange 3) 0))]}

@defproc*[([(flatten [t tensor?] [start-dim exact-integer? 0]
                     [end-dim exact-integer? -1])
            tensor?]
           [(flatten [v any/c]) list?])]{
On a tensor, a view with the axes from @racket[start-dim] through
@racket[end-dim] merged into one, so @racket[(flatten x 1)] turns a batch
of feature maps into a batch of vectors. On anything else,
@racketmodname[racket/list]'s @racket[flatten].

@torch-examples[(shape (flatten (zeros 2 3 4) 1))]}

@section{Activations}

@deftogether[(@defproc[(sigmoid [t tensor?]) tensor?]
              @defproc[(leaky-relu [t tensor?]
                                   [#:negative-slope slope real? 0.01])
                       tensor?])]{
The logistic function, and the rectifier with a small slope for negative
inputs. @racket[tanh] is generic over tensors and reals, like
@racket[exp].

@torch-examples[(sigmoid (tensor '(0.0)))]}

@defproc[(gelu [t tensor?]
               [#:approximate approximate (or/c 'none 'tanh) 'none])
         tensor?]{
The Gaussian error linear unit, the activation inside a transformer's
feed-forward block: @tt{x @"·" @"Φ"(x)}, @tt{@"Φ"} the
standard normal distribution function. With @racket[approximate]
@racket['tanh] it is the tanh approximation
@tt{0.5x(1 + tanh(@"√"(2/@"π")(x + 0.044715x@superscript{3})))}
instead, PyTorch's @tt{approximate="tanh"}, which GPT-2 was trained with;
its weights expect that form. The two never differ by more than
@racket[5e-4].

@torch-examples[
(gelu (tensor '(-1.0 0.0 1.0)))
(gelu (tensor '(-1.0 0.0 1.0)) #:approximate 'tanh)
]}

@section{Softmax}

@deftogether[(@defproc[(softmax [t tensor?] [dim exact-integer?]) tensor?]
              @defproc[(log-softmax [t tensor?] [dim exact-integer?]) tensor?])]{
The softmax along @racket[dim], and its logarithm computed stably.
@racket[cross-entropy] takes raw logits and applies the latter itself;
@racket[nll-loss] takes the latter's output.

@torch-examples[(softmax (tensor '(1.0 2.0 3.0)) 0)]}

The largest entries, sorting and sampling from a distribution,
@racket[topk], @racket[argsort] and @racket[multinomial], have a chapter of
their own, @emph{Ordering and sampling}.

@section{Spatial}

@defproc[(conv2d [t tensor?]
                 [weight tensor?]
                 [#:bias bias (or/c tensor? #f) #f]
                 [#:stride stride (or/c exact-integer?
                                        (list/c exact-integer? exact-integer?))
                           1]
                 [#:padding padding (or/c exact-integer?
                                          (list/c exact-integer? exact-integer?))
                            0]
                 [#:dilation dilation (or/c exact-integer?
                                            (list/c exact-integer? exact-integer?))
                             1]
                 [#:groups groups exact-integer? 1])
         tensor?]{
The 2-D convolution of an @tt{[N C H W]} batch with an
@tt{[out C/groups kH kW]} @racket[weight], a single integer applying to both
axes; the layer form is @racket[Conv2d].

@torch-examples[(shape (conv2d (zeros 1 3 8 8) (zeros 4 3 3 3) #:padding 1))]}

@defproc[(max-pool2d [t tensor?]
                     [kernel (or/c exact-positive-integer?
                                   (list/c exact-positive-integer?
                                           exact-positive-integer?))]
                     [#:stride stride (or/c #f exact-positive-integer?
                                            (list/c exact-positive-integer?
                                                    exact-positive-integer?))
                               #f]
                     [#:padding padding (or/c exact-nonnegative-integer?
                                              (list/c exact-nonnegative-integer?
                                                      exact-nonnegative-integer?))
                                0]
                     [#:dilation dilation (or/c exact-positive-integer?
                                                (list/c exact-positive-integer?
                                                        exact-positive-integer?))
                                 1]
                     [#:ceil-mode ceil-mode boolean? #f])
         tensor?]{
Max pooling over an @tt{[N C H W]} batch; the stride defaults to the
kernel size. The layer form is @racket[MaxPool2d].

@torch-examples[(shape (max-pool2d (zeros 1 1 8 8) 2))]}

@defproc[(upsample-nearest2d [t tensor?] [#:scale scale exact-positive-integer? 2])
         tensor?]{
Each pixel of an @tt{[N C H W]} batch repeated @racket[scale] times along
both spatial axes.

@torch-examples[(shape (upsample-nearest2d (zeros 1 1 4 4)))]}

@defproc[(upsample-bicubic2d [t tensor?]
                             [size (list/c exact-positive-integer?
                                           exact-positive-integer?)]
                             [#:align-corners? align-corners? boolean? #f])
         tensor?]{
A floating @tt{[N C H W]} batch resized bicubically to @racket[size], as
@tt{F.interpolate(mode="bicubic", size=...)} without antialiasing.

@torch-examples[(shape (upsample-bicubic2d (randn 1 3 4 4) '(7 9)))]}

@defproc[(affine-grid [theta tensor?]
                      [size (list/c exact-positive-integer?
                                    exact-positive-integer?
                                    exact-positive-integer?
                                    exact-positive-integer?)]
                      [#:align-corners? align-corners? boolean? #f])
         tensor?]{
@tt{F.affine_grid}: the @tt{[N H W 2]} sampling grid of a batch of
@tt{[N 2 3]} affine maps @racket[theta], for an output of size
@racket[(list N C H W)], in the normalised coordinates @racket[grid-sample]
reads. @racket[theta] is floating and its @tt{N} is @racket[size]'s.

@torch-examples[(shape (affine-grid (randn 2 2 3) '(2 3 8 8)))]}

@defproc[(grid-sample [t tensor?]
                      [grid tensor?]
                      [#:mode mode (or/c 'bilinear 'nearest 'bicubic) 'bilinear]
                      [#:padding-mode padding-mode
                                      (or/c 'zeros 'border 'reflection)
                                      'zeros]
                      [#:align-corners? align-corners? boolean? #f])
         tensor?]{
@tt{F.grid_sample} on a floating @tt{[N C H W]} batch: each point of an
@tt{[N Ho Wo 2]} @racket[grid], with @racket[t]'s @tt{N}, dtype and device,
reads @racket[t] at its normalised @tt{(x, y)}. Differentiable in both
arguments.

@torch-examples[
(define x (randn 1 1 3 4))
(define (sampled a)
  (grid-sample x (affine-grid (tensor `(((,a 0.0 0.0) (0.0 1.0 0.0))))
                              '(1 1 3 4))
               #:mode 'nearest))
(item (max (abs (- (sampled 1.0) x))))
(item (max (abs (- (sampled -1.0) (flip x 3)))))]}

@section{Normalization}

@defproc[(batch-norm [t tensor?]
                     [#:running-mean running-mean (or/c tensor? #f) #f]
                     [#:running-var running-var (or/c tensor? #f) #f]
                     [#:weight weight (or/c tensor? #f) #f]
                     [#:bias bias (or/c tensor? #f) #f]
                     [#:training? training? boolean? #f]
                     [#:momentum momentum real? 0.1]
                     [#:eps eps real? 1e-5])
         tensor?]{
Batch normalization over the channel axis of an @tt{[N C ...]} input, by
the batch's statistics when @racket[training?] and by the running ones
otherwise; the layer forms are @racket[BatchNorm1d] and
@racket[BatchNorm2d]. @racket[running-mean] and @racket[running-var]
come as a pair, required unless @racket[training?] is true.

@torch-examples[(shape (batch-norm (randn 4 3) #:training? #t))]}

@section{Length}

@defproc[(length [v sized?]) exact-nonnegative-integer?]{
Python's @tt{len}, shadowing @racketmodname[racket/base]'s @racket[length]
the way @racket[+] is shadowed: a list, vector, string or hash answers what
it always did, a tensor answers its first dimension, and a dataset or
loader answers its number of items or batches.

@torch-examples[
(length '(1 2 3))
(length (zeros 4 2))
]

A rank-zero tensor has no length, as @tt{len} of a 0-d tensor raises.}

@defproc[(sized? [v any/c]) boolean?]{
Recognises anything @racket[length] accepts.}

@defthing[gen:sized any/c]{
The generic behind @racket[length], with that one method. A structure
implements it with @racket[#:methods]; @racket[define-dataset] does so for
every dataset, which is what lets @racket[length] answer a
@racket[dataloader].}

@section{Shadowed names}

A few operations share a name with @racketmodname[racket/base]. Each is
generic: a tensor argument dispatches to libtorch, and anything else defers
to the binding @racketmodname[racket/base] provides, so requiring
@racketmodname[torch] never breaks numeric code that was already in the
module. @racket[length], above, is the same kind of generic.

@deftogether[(@defidform[abs] @defidform[cos] @defidform[exp]
              @defidform[log] @defidform[sin] @defidform[sqrt]
              @defidform[tanh] @defidform[max] @defidform[min]
              @defidform[sort])]{
Generic over tensors and the values @racketmodname[racket/base] accepts.}

@deftogether[(@defidform[+] @defidform[-] @defidform[*] @defidform[/])]{
The arithmetic operators, provided as renames rather than contracted
wrappers so the numeric path costs nothing. Numeric operands take
@racketmodname[racket/base]'s path; a tensor operand on either side
dispatches to the tensor operation, and a chain folds left.

@torch-examples[
(+ 1 2)
(+ (tensor '(1 2 3)) (tensor '(10 20 30)))
(+ (tensor '(1 2 3)) 10)
]}

@deftogether[(@defidform[<] @defidform[<=] @defidform[>] @defidform[>=])]{
The ordering comparisons, provided as renames like the arithmetic
operators. Reals take @racketmodname[racket/base]'s path, chains included.
A tensor on either side dispatches to @racket[lt], @racket[le], @racket[gt]
or @racket[ge], a real on the left mirrored, and takes exactly two operands.

@torch-examples[
(< 1 2 3)
(>= (tensor '(1 2 3)) 2)
(< 2 (tensor '(1 2 3)))
(eval:error (< 0 (tensor '(1 2 3)) 3))
]}

@section[#:tag "generated-ops"]{Generated operations}

@defmodule[torch/generated]

One binding for each ATen operator the library uses, generated from ATen's
schema. The module is unstable: arguments are positional, in ATen's order, with
no contracts, and an operator moves to @racketmodname[torch] when it gains one.
These are the ones the worked examples use.

@defproc[(mean-dim [t tensor?] [dims (or/c (listof exact-integer?) #f)]
                   [keepdim boolean?] [dtype (or/c symbol? #f)])
         tensor?]{
The mean over @racket[dims], and over every dimension when it is @racket[#f].}

@defproc[(linalg-vector-norm [t tensor?] [ord flonum?]
                             [dims (or/c (listof exact-integer?) #f)]
                             [keepdim boolean?] [dtype (or/c symbol? #f)])
         tensor?]{
The @racket[ord]-norm over @racket[dims], as @tt{torch.linalg.vector_norm}.}

@defproc[(foreach-lerp-scalar! [ts (listof tensor?)] [targets (listof tensor?)]
                               [weight real?])
         (listof tensor?)]{
Moves each tensor toward its target by @racket[weight] of the distance, in place.

@torch-examples[
(require (only-in torch/generated foreach-lerp-scalar! linalg-vector-norm mean-dim))
(define m (tensor '((3.0 4.0) (6.0 8.0))))
(mean-dim m '(0) #t #f)
(linalg-vector-norm m 2.0 '(1) #f #f)
(foreach-lerp-scalar! (list m) (list (zeros 2 2)) 0.5)
]}
