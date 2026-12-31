#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels
          (for-label (only-in torch/data/loader dataloader define-dataset)))

@title{Operations on tensors}

@defmodule[torch #:link-target? #f]

A scalar argument is any real number. An exact integer, whether a scalar, a
dim, a position or a size, must fit in 64 bits.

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

The result's dtype is PyTorch's. An exact integer keeps an integer tensor's
dtype, and a @racket['uint8] result wraps; an inexact one gives the default
float dtype.

@torch-examples[
(tensor->list (mul (tensor '(1.0 2.0)) 3.0))
(+ (tensor '(250) #:dtype 'uint8) 10)
(+ (tensor '(250) #:dtype 'uint8) 10.0)
]}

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
Elementwise quotient, with the same broadcasting and at-least-one-tensor
rules as @racket[mul]; integer operands give a float quotient. A real over a
tensor is divided by each entry. @racket[/] is the operator spelling.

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

@deftogether[(@defproc[(floor [x (or/c tensor? real?)]) (or/c tensor? real?)]
              @defproc[(ceil [t tensor?]) tensor?]
              @defproc[(round [x (or/c tensor? real?)]
                              [#:decimals decimals (or/c #f exact-integer?) #f])
                       (or/c tensor? real?)]
              @defproc[(sign [t tensor?]) tensor?])]{
Rounding down, up and to the nearest integer, a half going to the even one,
and the sign. An integer tensor is unchanged by the first three, and a bool
one refused. @racket[#:decimals] needs a float tensor.

@torch-examples[
(round (tensor '(0.5 1.5 2.5)))
(round (tensor '(0.126 -3.14159)) #:decimals 2)
]}

@deftogether[(@defproc[(asin [x (or/c tensor? number?)]) (or/c tensor? number?)]
              @defproc[(log1p [t tensor?]) tensor?]
              @defproc[(isnan [t tensor?]) tensor?]
              @defproc[(isinf [t tensor?]) tensor?]
              @defproc[(isfinite [t tensor?]) tensor?])]{
The arcsine, the logarithm of @racket[t] plus 1, and whether each element is
NaN, infinite or neither, as a bool tensor.

@torch-examples[(isfinite (tensor '(1.0 +inf.0 +nan.0)))]}

@defproc[(remainder [a (or/c tensor? real?)] [b (or/c tensor? real?)])
         (or/c tensor? integer?)]{
What is left of @racket[a] after the quotient by @racket[b] rounded down, so it
has @racket[b]'s sign. On two integers it is @racketmodname[racket/base]'s,
which has @racket[a]'s sign.

@torch-examples[
(remainder (tensor '(-7 7)) 3)
(remainder -7 3)
]}

@section{Logic}

@deftogether[(@defproc[(logical-and [a tensor?] [b tensor?]) tensor?]
              @defproc[(logical-or [a tensor?] [b tensor?]) tensor?]
              @defproc[(logical-not [t tensor?]) tensor?])]{
Elementwise, a nonzero element counting as true: a bool tensor.

@torch-examples[
(define t (tensor '(-1.0 0.5 2.0)))
(logical-and (> t 0) (< t 1))
]}

@defproc*[([(bitwise-xor [a (or/c tensor? exact-integer?)]
                         [b (or/c tensor? exact-integer?)])
            tensor?]
           [(bitwise-xor [n exact-integer?] ...) exact-integer?])]{
The exclusive or of integer or bool tensors, one of them perhaps an integer.
On integers alone, @racketmodname[racket/base]'s.

@torch-examples[(bitwise-xor (tensor '(5 6)) 3)]}

@deftogether[(@defproc[(isclose [a tensor?] [b tensor?]
                                [#:rtol rtol (>=/c 0) 1e-5]
                                [#:atol atol (>=/c 0) 1e-8]
                                [#:equal-nan? equal-nan? boolean? #f])
                       tensor?]
              @defproc[(allclose [a tensor?] [b tensor?]
                                 [#:rtol rtol (>=/c 0) 1e-5]
                                 [#:atol atol (>=/c 0) 1e-8]
                                 [#:equal-nan? equal-nan? boolean? #f])
                       boolean?])]{
Whether @racket[a] is within @racket[atol] plus @racket[rtol] times the size of
@racket[b], elementwise or everywhere. The dtypes must match, and
@racket[+inf.0] is a tolerance.

@torch-examples[
(isclose (tensor '(1.0 2.0)) (tensor '(1.000001 2.1)))
(allclose (tensor '(1.0 2.0)) (tensor '(1.000001 2.1)))
]}

@defproc[(equal [a tensor?] [b tensor?]) boolean?]{
Whether two tensors have one shape and equal values, whatever their dtypes.
NaN equals nothing, itself included.

@torch-examples[(equal (tensor '(1 2)) (tensor '(1.0 2.0)))]}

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
to the end, and @racket[..] for however many whole axes lie between; on its
own, @racket[_] adds an axis of length one. Fully indexed, it answers the
element as a number or boolean. The tokens are matched by name, so they need no
import.

An index vector is a list, a vector, or an int64 or int32 tensor. Several of
them pair up: @racket[(ref t '(0 1) '(1 2))] is the two elements
@tt{t[[0, 1], [1, 2]]}, not a block. A bool tensor is a mask over the axes it
covers. A result picked by an index vector or a mask is a copy; any other is a
view. A second @racket[..], and a position into an axis of length 0, are refused.

A position out of range in an index tensor on a GPU is found after the call, as in
PyTorch: the error comes when a result is read, and every later CUDA call in the
process fails.

@torch-examples[
(define m (reshape (arange 12) 3 4))
(ref m 1 2)
(ref m : (: 1 3))
(ref m '(0 1) '(1 2))
(ref m '(2 0))
(ref (ref m '(2 0)) : '(1 3))
]}

@defform[(ref! t spec ... value)]{
Writes @racket[value], a tensor, a real or a boolean, into the selection, in
place. A number follows @racket[fill-value/c], except that
@racket['float16] and @racket['bfloat16] round one past their largest value to an
infinity. Through an index vector or a mask, a tensor needs @racket[t]'s dtype;
one element on the CPU is cast where a lone mask is the only index vector.

@racket[value] may not partly overlap what it is written over, nor share storage
with @racket[t] through an index vector or a mask. Except through
an index vector or a mask, two elements of the selection may not share a place,
as those of @racket[expand] do.

@torch-examples[
(define m (zeros 2 3))
(ref! m '(0 1) '(1 2) 7)
m
]}

@deftogether[(@defproc[(tensor-ref [t tensor?] [spec any/c] ...)
                       (or/c tensor? number? boolean?)]
              @defproc[(tensor-ref! [t tensor?] [value (or/c tensor? real? boolean?)]
                                    [spec any/c] ...)
                       void?])]{
The procedures behind @racket[ref] and @racket[ref!]. A slice is written
@racket[(:: start stop step)], a new axis @racket[#f], and the rest of the
axes @racket['...].

@torch-examples[(tensor-ref (reshape (arange 6) 2 3) (::) '(0 2))]}

@deftogether[(@defproc*[([(:: [stop (or/c exact-integer? #f) #f]) slice?]
                         [(:: [start (or/c exact-integer? #f)]
                              [stop (or/c exact-integer? #f)]
                              [step exact-integer? 1])
                          slice?])]
              @defproc[(slice? [v any/c]) boolean?])]{
A slice for @racket[tensor-ref] and @racket[tensor-ref!], and its predicate.
@racket[#f] leaves an end open.}

@deftogether[(@defproc[(gather [t tensor?] [dim exact-integer?] [index tensor?])
                       tensor?]
              @defproc[(scatter [t tensor?] [dim exact-integer?] [index tensor?]
                                [src (or/c tensor? real? boolean?)])
                       tensor?])]{
@racket[gather] picks an element of @racket[t] for each entry of @racket[index],
its position along @racket[dim]. @racket[scatter] is the inverse: a copy of
@racket[t] with each element of @racket[src] written at that position. Where
two entries name one place, either may win. @racket[index] is int64 or int32. A
tensor without dimensions counts as a vector of one, and an empty @racket[index]
names no place.

@torch-examples[
(define picks (tensor '((2) (0))))
(gather (tensor '((1 2 3) (4 5 6))) 1 picks)
(scatter (zeros 2 3) 1 picks 1)
]}

@defproc[(index-select [t tensor?] [dim exact-integer?] [indices tensor?])
         tensor?]{
The slices at each of @racket[indices], an int64 or int32 vector, along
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

@section{Splitting and repeating}

@deftogether[(@defproc[(split [t tensor?] [size (or/c size/c (listof size/c))]
                              [dim exact-integer? 0])
                       (listof tensor?)]
              @defproc[(split-with-sizes [t tensor?] [sizes (listof size/c)]
                                         [dim exact-integer? 0])
                       (listof tensor?)]
              @defproc[(chunk [t tensor?] [chunks exact-positive-integer?]
                              [dim exact-integer? 0])
                       (listof tensor?)]
              @defproc[(unbind [t tensor?] [dim exact-integer? 0])
                       (listof tensor?)])]{
Views of @racket[t] in pieces along @racket[dim]: of @racket[size] each, the
last one shorter if need be; of the listed @racket[sizes], which must add up to
the whole; at most @racket[chunks] of one length; or every slice, without
@racket[dim].

@torch-examples[
(split (arange 5) 2)
(split (arange 5) '(1 4))
(length (chunk (arange 6) 4))
(unbind (tensor '((1 2) (3 4))) 1)
]}

@deftogether[(@defproc[(repeat [t tensor?] [count size/c] ...) tensor?]
              @defproc*[([(expand [t tensor?] [size (or/c -1 size/c)] ...) tensor?]
                         [(expand [stx any/c]) syntax?])])]{
@racket[repeat] is @racket[t] tiled @racket[count] times along each axis, a
copy. @racket[expand] stretches axes of length one to @racket[size] without
copying, and @racket[-1] keeps an axis. Both take their numbers as one list too,
and more numbers than axes add leading ones. On anything but a tensor,
@racket[expand] is @racketmodname[racket/base]'s.

@torch-examples[
(repeat (tensor '(1 2)) 2 3)
(expand (tensor '((1) (2))) -1 3)
]}

@defproc[(repeat-interleave [t tensor?] [repeats (or/c size/c tensor?)]
                            [dim (or/c exact-integer? #f) #f])
         tensor?]{
Each slice along @racket[dim] repeated in place: @racket[repeats] times, or as
often as its entry in an integer tensor says. Without @racket[dim], the
elements of the flattened tensor.

@torch-examples[
(repeat-interleave (tensor '(1 2)) 2)
(repeat-interleave (tensor '((1 2) (3 4))) (tensor '(1 2)) 0)
]}

@defproc[(meshgrid [t tensor?] ... [#:indexing indexing (or/c 'ij 'xy) 'ij])
         (listof tensor?)]{
One grid per vector, holding that vector's coordinate at every point. Under
@racket['xy] the first two axes trade places. The vectors may come as one list.

@torch-examples[(meshgrid (arange 2) (arange 3))]}

@defproc[(diag [t tensor?] [diagonal exact-integer? 0]) tensor?]{
The matrix with vector @racket[t] on a diagonal, or the diagonal of matrix
@racket[t]: a copy either way. @racket[diagonal] counts up from the main one.

@torch-examples[(diag (tensor '(1 2)))
                (diag (tensor '((1 2) (3 4))) 1)]}

@defproc[(clone [t tensor?]) tensor?]{
A copy of @racket[t] with storage of its own, through which gradients flow.}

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

@defproc[(elu [t tensor?] [#:alpha alpha real? 1.0]) tensor?]{
@racket[t] where it is positive, else @tt{alpha (exp(t) - 1)}.

@torch-examples[(elu (tensor '(-2.0 0.0 1.0)))]}

@defproc[(softplus [t tensor?] [#:beta beta real? 1] [#:threshold threshold real? 20]) tensor?]{
A smooth @racket[relu], @tt{log(1 + exp(beta t)) / beta}; @racket[t] itself where
@tt{beta t} is above @racket[threshold].

@torch-examples[(softplus (tensor '(-1.0 0.0 1.0)))]}

@defproc[(cosine-similarity [a tensor?] [b tensor?] [dim exact-integer? 1]
                            [#:eps eps (>=/c 0) 1e-8]) tensor?]{
The cosine of the angle between @racket[a] and @racket[b] along @racket[dim]. A
length below @racket[eps] counts as @racket[eps], so a zero vector gives 0. Two
vectors need @racket[dim] 0.

@torch-examples[
(cosine-similarity (tensor '((1.0 0.0) (0.0 2.0))) (tensor '((1.0 1.0) (0.0 -3.0))))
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
                     [#:ceil-mode? ceil-mode? boolean? #f])
         tensor?]{
Max pooling over an @tt{[N C H W]} batch; the stride defaults to the
kernel size. The layer form is @racket[MaxPool2d].

@torch-examples[(shape (max-pool2d (zeros 1 1 8 8) 2))]}

@defproc[(avg-pool2d [t tensor?]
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
                     [#:ceil-mode? ceil-mode? boolean? #f]
                     [#:count-include-pad? count-include-pad? boolean? #t]
                     [#:divisor-override divisor (or/c #f exact-positive-integer?) #f])
         tensor?]{
The mean of each window of an @tt{[N C H W]} batch; the stride defaults to the
kernel size, and the padding is at most half of it. @racket[ceil-mode?] keeps a
last window that only partly fits, @racket[count-include-pad?] counts the
padding's zeros, and @racket[divisor] divides in place of the window's size.

@torch-examples[(avg-pool2d (tensor '(((1.0 2.0 3.0 4.0) (5.0 6.0 7.0 8.0)))) 2)]}

@defproc[(adaptive-avg-pool2d [t tensor?]
                              [size (or/c size/c
                                          (list/c (or/c #f size/c) (or/c #f size/c)))])
         tensor?]{
The means of the windows that cut an @tt{[N C H W]} batch to @racket[size];
@racket[#f] keeps the input's length.

@torch-examples[
(define x (tensor '(((1.0 2.0 3.0 4.0) (5.0 6.0 7.0 8.0)))))
(adaptive-avg-pool2d x 1)
(adaptive-avg-pool2d x '(#f 2))
]}

@defproc[(avg-pool1d [t tensor?] [kernel-size (or/c exact-positive-integer? (list/c exact-positive-integer?))]
                     [#:stride stride (or/c #f exact-positive-integer? (list/c exact-positive-integer?)) #f]
                     [#:padding padding (or/c exact-nonnegative-integer? (list/c exact-nonnegative-integer?)) 0]
                     [#:ceil-mode? ceil-mode? boolean? #f]
                     [#:count-include-pad? count-include-pad? boolean? #t]) tensor?]{
@racket[avg-pool2d] over one dimension, of @tt{[N C L]} or @tt{[C L]}.

@torch-examples[(avg-pool1d (tensor '((1.0 2.0 3.0 4.0))) 2)]}

@defproc[(interpolate [t tensor?]
                      [#:size size (or/c #f size/c (non-empty-listof size/c)) #f]
                      [#:scale-factor scale-factor
                                      (or/c #f (and/c rational? (not/c negative?))
                                            (non-empty-listof (and/c rational? (not/c negative?))))
                                      #f]
                      [#:mode mode (or/c 'nearest 'nearest-exact 'area 'linear 'bilinear 'bicubic 'trilinear)
                              'nearest]
                      [#:align-corners? align-corners? boolean? #f]
                      [#:antialias? antialias? boolean? #f]) tensor?]{
Resizes the dimensions after the first two, to @racket[size] or by
@racket[scale-factor], rounding down; one of them is needed. Only
@racket['area] takes a length of 0. @racket['linear] is for one
dimension, @racket['bilinear] and @racket['bicubic] for two,
@racket['trilinear] for three. Only those four take @racket[align-corners?], and
only @racket['bilinear] and @racket['bicubic] take @racket[antialias?].

@torch-examples[
(define image (tensor '((((1.0 2.0) (3.0 4.0))))))
(interpolate image #:scale-factor 2)
(interpolate image #:size 3 #:mode 'bilinear)
(interpolate image #:size '(1 2) #:mode 'area)
]}

@defproc[(pad [t tensor?] [padding (listof exact-integer?)]
              [#:mode mode (or/c 'constant 'reflect 'replicate 'circular) 'constant]
              [#:value value (or/c #f real?) #f]) tensor?]{
Adds elements at the ends of the last dimensions. @racket[padding] holds a count
before and a count after for each, the last dimension first; a negative count
crops. @racket['constant] adds @racket[value], or 0. The other modes pad the last
one to three dimensions, of a tensor with one or two more.

@torch-examples[
(define m (tensor '((1 2 3) (4 5 6))))
(pad m '(1 2))
(pad m '(0 0 1 0) #:value 9)
(pad m '(1 1) #:mode 'reflect)
]}

@defproc[(pixel-shuffle [t tensor?] [upscale-factor exact-positive-integer?]) tensor?]{
Rearranges @tt{[… C r² H W]} into @tt{[… C H r W r]}.

@torch-examples[(pixel-shuffle (reshape (arange 4) 1 4 1 1) 2)]}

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
              @defidform[tanh] @defidform[sort])]{
Generic over tensors and the values @racketmodname[racket/base] accepts, as are
@racket[max], @racket[min], @racket[floor], @racket[round], @racket[asin],
@racket[remainder], @racket[bitwise-xor] and @racket[expand]. @racket[argmax], @racket[argmin],
@racket[flatten] and @racket[take] do the same for @racketmodname[racket/list],
which a module requires with @racket[except-in].}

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
