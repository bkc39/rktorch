#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Tensors}

@defmodule[torch #:link-target? #f]

A tensor is a rectangular array of numbers with one element type, resident
on one device.

@section{Construction}

@defproc[(tensor [data (or/c real? boolean? list? vector? f32vector? s64vector?
                             bytes?)]
                 [#:device device (or/c device/c #f) #f]
                 [#:dtype dtype (or/c dtype/c #f) #f]
                 [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
Builds a tensor from Racket data: a number or boolean, or a list nested as deeply as
the tensor has dimensions. The nesting becomes the shape, and every row at
a given depth must be the same length. A @racket[bytes?] gives a
@racket['uint8] tensor, and an @racket[f32vector?] or @racket[s64vector?]
is the zero-copy path for bulk data already in the right layout.

Without @racket[#:dtype] the element type is inferred as PyTorch infers it
--- exact integers give @racket['int64], any inexact number gives
@racket['float32], booleans alone give @racket['bool]:

@torch-examples[
(tensor '((1 2) (3 4)))
(dtype (tensor '(1.0 2.0)))
(dtype (tensor '(1.0 2.0) #:dtype 'int64))
(tensor '(#t #f))
]

Integer and bool dtypes store a number as @racket[fill-value/c] says, and
refuse one out of range, where a cast with @racket[to] wraps:

@torch-examples[
(tensor '(-128 2.9 127) #:dtype 'int8)
(eval:error (tensor '(300) #:dtype 'int8))
(to (tensor '(300)) 'int8)
]}

@defproc[(tensor? [v any/c]) boolean?]{
Returns @racket[#t] if @racket[v] is a tensor.}

@section{Creation by shape}

These take the dimensions as ordinary arguments rather than a list, and all
accept the same @racket[#:device], @racket[#:dtype] and
@racket[#:requires-grad?] keywords as @racket[tensor].

@racket[zeros] is documented with the placement keywords it shares with the
rest of the family, under @secref["Placement_at_construction"].

@torch-examples[(zeros 2 3)]

@defproc[(ones [dim size/c] ...
               [#:device device device/c #f]
               [#:dtype dtype dtype/c #f]
               [#:requires-grad? requires-grad? boolean? #f])
        tensor?]{
As @racket[zeros], filled with ones. Unlike @racket[tensor], the creation
family accepts the whole of @racket[dtype/c].

@torch-examples[(ones 2 2)]}

@defproc[(randn [dim size/c] ...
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

@defproc*[([(arange [end real?]
                    [#:device device device/c #f]
                    [#:dtype dtype (and/c dtype/c (not/c 'bool)) #f]
                    [#:requires-grad? requires-grad? boolean? #f])
            tensor?]
           [(arange [start real?] [end real?] [step real? 1]
                    [#:device device device/c #f]
                    [#:dtype dtype (and/c dtype/c (not/c 'bool)) #f]
                    [#:requires-grad? requires-grad? boolean? #f])
            tensor?])]{
The numbers from @racket[start], or 0, up to but not including @racket[end],
@racket[step] apart, as Python's @tt{range} and @tt{torch.arange} count. It is
int64 when every number given is an exact integer, else float32.

@torch-examples[
(arange 6)
(arange 0 1 0.25)
(arange 6 #:dtype 'float32)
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

@deftogether[(@defproc[(empty-tensor [dim size/c] ...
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

@defproc[(rand [dim size/c] ...
               [#:device device device/c #f]
               [#:dtype dtype (or/c 'float32 'float64) #f]
               [#:requires-grad? requires-grad? boolean? #f]
               [#:generator generator (or/c generator? #f) #f])
         tensor?]{
As @racket[randn], drawing uniformly from @tt{[0, 1)}.}

@defproc*[([(randint [high exact-integer?] [size (listof size/c)]
                     [#:device device device/c #f]
                     [#:dtype dtype dtype/c 'int64]
                     [#:requires-grad? requires-grad? boolean? #f]
                     [#:generator generator (or/c generator? #f) #f])
            tensor?]
           [(randint [low exact-integer?] [high exact-integer?]
                     [size (listof size/c)]
                     [#:device device device/c #f]
                     [#:dtype dtype dtype/c 'int64]
                     [#:requires-grad? requires-grad? boolean? #f]
                     [#:generator generator (or/c generator? #f) #f])
            tensor?])]{
Integers drawn evenly from @racket[low], or 0, up to but not including
@racket[high]; int64 unless @racket[dtype] is given. A float @racket[dtype]
refuses a range that rounding to it leaves empty.

@torch-examples[(manual-seed! 0)
                (randint 10 '(2 3))]}

@defproc[(uniform! [t (and/c tensor?
                             (λ (t)
                               (memq (dtype t)
                                     '(float16 bfloat16 float32 float64))))]
                   [low real? 0.0]
                   [high real? 1.0]
                   [#:generator generator (or/c generator? #f) #f]
                   [#:return-self? return-self? boolean? #f])
         (or/c void? tensor?)]{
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
                  [#:generator generator (or/c generator? #f) #f]
                  [#:return-self? return-self? boolean? #f])
         (or/c void? tensor?)]{
@tt{Tensor.normal_}: fills @racket[t] in place with normal draws. A
@racket[std] of 0 fills @racket[mean] and still advances the stream, which
@secref["streams"] gives.}

@defproc[(full [value (or/c real? boolean?)] [dim size/c] ...
               [#:device device device/c #f]
               [#:dtype dtype dtype/c #f]
               [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
A tensor of the given shape filled with @racket[value], as
@tt{torch.full}. An exact integer gives an int64 tensor, a boolean a bool one
and any other real a float32 one, unless @racket[dtype] is given.
@racket[(* 1.0 0)] is the exact @racket[0]: give the dtype when the value is
computed.

The value must satisfy @racket[(fill-value/c dtype)]: @racket['int8] refuses
@racket[300] and @racket['float32] refuses @racket[1e300].

@torch-examples[(full 7 2 2)
                (full 7.0 2)
                (full #t 2)]}

@defproc[(fill-value/c [dtype dtype/c 'float32]) flat-contract?]{
The values @racket[full], @racket[full-like] and @racket[fill!] accept for
@racket[dtype]. A boolean stands for 1 or 0 at every dtype:

@tabular[#:sep @hspace[2]
         #:style 'boxed
         #:row-properties '(bottom-border ())
(list (list @bold{Dtype} @bold{Accepts} @bold{Stores})
      (list "integer"
            "a real from the lowest value up to, but not including, one past the highest"
            "the value, a fraction truncated")
      (list @racket['uint8] "an exact integer from −255 to −1 too" "256 more")
      (list @racket['bool] "any real" "false for 0, else true")
      (list "float" "NaN, an infinity, a real within the largest finite value"
            "the nearest value"))]

@torch-examples[
(full 2.5 2 #:dtype 'int64)
(full -1 2 #:dtype 'uint8)
(eval:error (full 300 2 #:dtype 'int8))
]}

@defproc[(eye [n size/c] [m size/c n]
              [#:device device device/c #f]
              [#:dtype dtype dtype/c #f]
              [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
The @racket[n] by @racket[m] identity, ones on the diagonal.

@torch-examples[(eye 2)]}

@defproc[(one-hot [t tensor?] [num-classes exact-integer? -1]) tensor?]{
An int64 tensor with a new last axis: 1 at the class each int64 element of
@racket[t] names, 0 elsewhere. @racket[-1] takes one class more than the
largest.

@torch-examples[(one-hot (tensor '(0 2)))]}

@deftogether[(@defproc[(ones-like [t tensor?]
                                  [#:device device device/c #f]
                                  [#:dtype dtype dtype/c #f]
                                  [#:requires-grad? requires-grad? boolean? #f])
                       tensor?]
              @defproc[(full-like [t tensor?] [value (or/c real? boolean?)]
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

@defproc[(tensor->list [t tensor?]) (listof (or/c real? boolean?))]{
The elements as a flat Racket list, in row-major order, whatever the
tensor's shape: booleans from a bool tensor, numbers from any other.

@torch-examples[
(tensor->list (tensor '((1 2) (3 4))))
(tensor->list (> (tensor '((1 2) (3 4))) 2))
]}

@defproc[(tensor->vector [t tensor?])
         (or/c f32vector? f64vector? s64vector? bytes?)]{
The elements in row-major order, in one homogeneous vector: bytes from uint8,
an @racket[s64vector] from any other integer dtype, an @racket[f64vector]
from float64 and an @racket[f32vector] from the rest, so a bool tensor gives
@racket[1.0] and @racket[0.0].

@torch-examples[(tensor->vector (tensor '((1 2) (3 4)) #:dtype 'uint8))]}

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
The elements of @racket[t] in row-major order, as @racket[tensor->list]
lists them: Python's
@tt{for x in t.flatten()}, except that Python yields zero-dimensional
tensors. The elements are copied to the host once, when the iteration
starts.

@torch-examples[
(for/sum ([x (in-flattened-tensor (tensor '((1 2) (3 4))))]) x)
]}

@defproc[(item [t tensor?]) (or/c real? boolean?)]{
The single element of a one-element tensor, as a Racket number, or as a
boolean from a bool tensor. Raises if the tensor holds anything other than
exactly one element.

@torch-examples[
(item (sum (tensor '((1 2) (3 4)))))
(if (item (tensor-any (zeros 3))) 'some 'none)
]}

@defproc[(tensor->string [t tensor?]) string?]{
The tensor as PyTorch prints it, which is also how a tensor displays at
the REPL.

@torch-examples[(display (tensor->string (tensor '((1 2) (3 4)))))]}
