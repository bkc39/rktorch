#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Tensors}

@defmodule[torch #:link-target? #f]

A tensor is a rectangular array of numbers with one element type, resident
on one device.

@section{Construction}

@defproc[(tensor [data (or/c real? list? vector? f32vector? s64vector?
                             bytes?)]
                 [#:device device (or/c device/c #f) #f]
                 [#:dtype dtype (or/c 'float32 'float64 'int64 'int32 'int16
                                      'int8 'uint8 'float16 'bfloat16 #f)
                          #f]
                 [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
Builds a tensor from Racket data: a number, or a list nested as deeply as
the tensor has dimensions. The nesting becomes the shape, and every row at
a given depth must be the same length. A @racket[bytes?] gives a
@racket['uint8] tensor, and an @racket[f32vector?] or @racket[s64vector?]
is the zero-copy path for bulk data already in the right layout.

Without @racket[#:dtype] the element type is inferred as PyTorch infers it
--- exact integers give @racket['int64], any inexact number gives
@racket['float32]:

@torch-examples[
(tensor '((1 2) (3 4)))
(dtype (tensor '(1.0 2.0)))
(dtype (tensor '(1.0 2.0) #:dtype 'int64))
]

An integer dtype truncates an inexact number. @racket['int32],
@racket['int16], @racket['int8] and @racket['uint8] refuse a number out of
range, where a cast with @racket[to] wraps:

@torch-examples[
(tensor '(-128 2.9 127) #:dtype 'int8)
(eval:error (tensor '(300) #:dtype 'int8))
(to (tensor '(300)) 'int8)
]

@racket['bool] is the one dtype not built here: compare a tensor, or cast one
with @racket[to-dtype].}

@defproc[(tensor? [v any/c]) boolean?]{
Returns @racket[#t] if @racket[v] is a tensor.}

@section{Creation by shape}

These take the dimensions as ordinary arguments rather than a list, and all
accept the same @racket[#:device], @racket[#:dtype] and
@racket[#:requires-grad?] keywords as @racket[tensor].

@racket[zeros] is documented with the placement keywords it shares with the
rest of the family, under @secref["Placement_at_construction"].

@torch-examples[(zeros 2 3)]

@defproc[(ones [dim exact-nonnegative-integer?] ...
               [#:device device device/c #f]
               [#:dtype dtype dtype/c #f]
               [#:requires-grad? requires-grad? boolean? #f])
        tensor?]{
As @racket[zeros], filled with ones. Unlike @racket[tensor], the creation
family accepts the whole of @racket[dtype/c].

@torch-examples[(ones 2 2)]}

@defproc[(randn [dim exact-nonnegative-integer?] ...
                [#:device device device/c #f]
                [#:dtype dtype (or/c 'float32 'float64) #f]
                [#:requires-grad? requires-grad? boolean? #f]
                [#:generator generator (or/c generator? #f) #f])
         tensor?]{
Draws each element independently from the standard normal distribution,
from @racket[generator] or else from @racket[(current-generator)], as
@tt{torch.randn(..., generator=g)}. The dtype must be a floating-point
one. Seed the global generator with @racket[manual-seed!] to repeat a
draw. A generator draws on its own device: @racket[rand] and
@racket[randn] refuse a generator on another device than the tensor they
build.

@torch-examples[
(manual-seed! 0)
(randn 2 2)
]}

@defproc[(arange [start real?]
                 [end real? #f]
                 [step real? #f]
                 [#:device device device/c #f]
                 [#:dtype dtype dtype/c #f]
                 [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
A one-dimensional tensor counting up to but not including @racket[end], in
increments of @racket[step], like Python's @tt{range} and PyTorch's
@tt{torch.arange}. Given one argument it is the end and the count starts at
zero; given two, they are the start and the end.

It stays @racket['float32] by default, so
@racket[(arange n #:dtype 'int64)] is the index vector
@tt{torch.arange(n)} produces.

@torch-examples[
(arange 6)
(tensor->list (arange 0 6 2))
(dtype (arange 6 #:dtype 'int64))
]}

@defproc[(linspace [start real?] [end real?] [steps size/c]
                   [#:device device device/c #f]
                   [#:dtype dtype (and/c dtype/c (not/c 'bool)) #f]
                   [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
@racket[steps] evenly spaced values from @racket[start] to @racket[end], both
included. The dtype is @racket['float32] unless given; an integer dtype
truncates each value, and @racket['bool] is refused. The spacing is computed
in floating point, so an integer endpoint beyond @racket[(expt 2 53)] is sure to
be exact only when @racket[steps] is 1.

@torch-examples[(linspace 0 1 5)
                (linspace 0 10 5 #:dtype 'int64)]}

@deftogether[(@defproc[(empty-tensor [dim exact-nonnegative-integer?] ...
                                     [#:device device device/c #f]
                                     [#:dtype dtype dtype/c #f]
                                     [#:requires-grad? requires-grad? boolean? #f])
                       tensor?]
              @defproc[(empty-like [t tensor?]
                                   [#:device device device/c #f]
                                   [#:dtype dtype dtype/c #f]
                                   [#:requires-grad? requires-grad? boolean? #f])
                       tensor?])]{
A tensor whose elements are not set: write every one before reading it.
@racket[empty-like] takes its shape, and its dtype and device unless given,
from @racket[t]. This is PyTorch's @tt{torch.empty}, renamed because
@racket[empty] is Racket's empty list.

@torch-examples[(shape (empty-tensor 2 3))
                (dtype (empty-like (tensor '(1 2))))]}

@defproc[(rand [dim exact-nonnegative-integer?] ...
               [#:device device device/c #f]
               [#:dtype dtype (or/c 'float32 'float64) #f]
               [#:requires-grad? requires-grad? boolean? #f]
               [#:generator generator (or/c generator? #f) #f])
         tensor?]{
As @racket[randn], drawing uniformly from @tt{[0, 1)}.}

@defproc[(uniform! [t (and/c tensor?
                             (λ (t)
                               (memq (dtype t)
                                     '(float16 bfloat16 float32 float64))))]
                   [low real? 0.0]
                   [high real? 1.0]
                   [#:generator generator (or/c generator? #f) #f])
         void?]{
@tt{Tensor.uniform_}: fills @racket[t] in place, uniform on @tt{[low, high)}.
@racket[low] is at most @racket[high], both within @racket[t]'s dtype's finite
range and at most its largest value apart. @Secref["streams"] gives the stream.
@torch-examples[
(define t (zeros 4))
(uniform! t -1 1 #:generator (make-generator 0))
t]}

@defproc[(normal! [t (and/c tensor?
                            (λ (t)
                              (memq (dtype t)
                                    '(float16 bfloat16 float32 float64))))]
                  [mean real? 0.0]
                  [std (>=/c 0) 1.0]
                  [#:generator generator (or/c generator? #f) #f])
         void?]{
@tt{Tensor.normal_}: fills @racket[t] in place with normal draws. A
@racket[std] of 0 fills @racket[mean] and still advances the stream, which
@secref["streams"] gives.}

@defproc[(full [value real?] [dim exact-nonnegative-integer?] ...
               [#:device device device/c #f]
               [#:dtype dtype dtype/c #f]
               [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
A tensor of the given shape filled with @racket[value], as
@tt{torch.full}. The value must satisfy @racket[(fill-value/c dtype)]: an
integer dtype refuses @racket[0.5] and @racket['float32] refuses
@racket[1e300].

@torch-examples[(full 7 2 2)]}

@defproc[(fill-value/c [dtype dtype/c 'float32]) flat-contract?]{
The values @racket[full] accepts for @racket[dtype]. A floating dtype takes
NaN, either infinity, or a real within its largest finite value, and
refuses a finite real past it; an accepted real is rounded to the nearest
value the dtype holds, possibly zero, as @racket[1e-50] is in
@racket['float16]. An integer dtype takes the integers it can hold, such as
−128 to 127 for @racket['int8] and 0 to 255 for @racket['uint8], and
@racket['bool] takes only 0 or 1. Without a dtype, @racket['float32] applies.

@tt{torch.full} also refuses an integer past the ends of @tt{int8},
@tt{int16}, @tt{int32} or @tt{int64}. It differs in two ways: it truncates a
fraction, filling 0 for @racket[0.5], and it wraps a @tt{uint8} fill from
−255 to −1, filling 255 for @racket[-1].}

@defproc[(eye [n exact-nonnegative-integer?] [m exact-nonnegative-integer? n]
              [#:device device device/c #f]
              [#:dtype dtype dtype/c #f]
              [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
The @racket[n] by @racket[m] identity, ones on the diagonal.

@torch-examples[(eye 2)]}

@deftogether[(@defproc[(ones-like [t tensor?]
                                  [#:device device device/c #f]
                                  [#:dtype dtype dtype/c #f]
                                  [#:requires-grad? requires-grad? boolean? #f])
                       tensor?]
              @defproc[(full-like [t tensor?] [value real?]
                                  [#:device device device/c #f]
                                  [#:dtype dtype dtype/c #f]
                                  [#:requires-grad? requires-grad? boolean? #f])
                       tensor?]
              @defproc[(randn-like [t tensor?]
                                   [#:device device device/c #f]
                                   [#:dtype dtype (or/c 'float32 'float64) #f]
                                   [#:requires-grad? requires-grad? boolean? #f]
                                   [#:generator generator (or/c generator? #f) #f])
                       tensor?]
              @defproc[(rand-like [t tensor?]
                                  [#:device device device/c #f]
                                  [#:dtype dtype (or/c 'float32 'float64) #f]
                                  [#:requires-grad? requires-grad? boolean? #f]
                                  [#:generator generator (or/c generator? #f) #f])
                       tensor?])]{
Each constructor with @racket[t]'s shape, device and dtype unless
overridden, as @tt{torch.ones_like} and friends; @racket[zeros-like] is
described with @racket[zeros]. The @racket[value] given to
@racket[full-like] must satisfy @racket[fill-value/c] at the dtype it
builds, so @racket[(full-like (zeros 2) 1e300)] is refused.
@racket[randn-like] and @racket[rand-like] draw from @racket[generator]
or else from @racket[(current-generator)], which must live on the device
of the tensor they build, as for @racket[rand]. The noise a
diffusion step adds is @racket[(randn-like x0)], so it lands where the
images live.

@torch-examples[(ones-like (zeros 2 3))]}

@defproc[(manual-seed! [seed exact-integer?]) void?]{
Seeds the global generator, so the draws that follow repeat. Seeded CPU
draws match PyTorch's for the same seed.}

@section{Queries}

@defproc[(shape [t tensor?]) (listof exact-nonnegative-integer?)]{
The dimensions, outermost first. The short name, and the one to prefer;
it is Python's @tt{t.shape}.

@torch-examples[(shape (tensor '((1 2 3) (4 5 6))))]}

@defproc[(tensor-shape [t tensor?]) (listof exact-nonnegative-integer?)]{
The same answer as @racket[shape], under the name that says which kind of
value it reads.}

@defproc[(dtype [t tensor?]) dtype/c]{
The element type, one of @racket[dtype/c]. The short name, and the one to
prefer; it is Python's @tt{t.dtype}.

@torch-examples[
(dtype (tensor '(1 2)))
(dtype (tensor '(1.0 2.0)))
]}

@defproc[(tensor-dtype [t tensor?]) dtype/c]{
The same answer as @racket[dtype], under the name that says which kind of
value it reads.}

@defproc[(numel [t tensor?]) exact-nonnegative-integer?]{
The number of elements, the product of the dimensions. The short name, and
the one to prefer; it is Python's @tt{t.numel()}.

@torch-examples[(numel (tensor '((1 2 3) (4 5 6))))]}

@defproc[(tensor-numel [t tensor?]) exact-nonnegative-integer?]{
The same answer as @racket[numel], under the name that says which kind of
value it reads.}

@defproc[(tensor-device [t tensor?]) device?]{
Where the storage lives: the same answer as @racket[device] given a tensor,
under the name that says which kind of value it reads. See
@secref["Devices_and_dtypes"].}

@section{Conversion out}

@defproc[(tensor->list [t tensor?]) list?]{
The elements as a flat Racket list, in row-major order, whatever the
tensor's shape.

@torch-examples[(tensor->list (tensor '((1 2) (3 4))))]}

@defproc[(in-tensor [t tensor?]) sequence?]{
The slices of @racket[t] along its first dimension, for a @racket[for]
clause: Python's @tt{for row in t}. Each slice is a view one dimension
smaller on @racket[t]'s device, so a vector yields zero-dimensional
tensors and writing into a slice writes into @racket[t]. @racket[t] needs
at least one dimension, as Python's loop does.

@torch-examples[
(for/list ([row (in-tensor (tensor '((1 2) (3 4))))])
  (tensor->list row))
]}

@defproc[(in-flattened-tensor [t tensor?]) sequence?]{
The elements of @racket[t] in row-major order, as Racket numbers: Python's
@tt{for x in t.flatten()}, except that Python yields zero-dimensional
tensors. The elements are copied to the host once, when the iteration
starts, as @racket[tensor->list] copies them.

@torch-examples[
(for/sum ([x (in-flattened-tensor (tensor '((1 2) (3 4))))]) x)
]}

@defproc[(item [t tensor?]) number?]{
The single element of a one-element tensor, as a Racket number. Raises if
the tensor holds anything other than exactly one element.

@torch-examples[(item (sum (tensor '((1 2) (3 4)))))]}

@defproc[(tensor->string [t tensor?]) string?]{
The tensor as PyTorch prints it, which is also how a tensor displays at
the REPL.

@torch-examples[(display (tensor->string (tensor '((1 2) (3 4)))))]}
