#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Operations in place}

@defmodule[torch #:link-target? #f]

Each writes its first argument, whose dtype and shape stay, and returns
nothing. With @racket[#:return-self? #t] it returns that same tensor, so that
calls chain. Under gradients a leaf that requires one refuses the write; wrap it
in @racket[with-no-grad].

@torch-examples[
(define x (tensor '(1.0 2.0 3.0)))
(add! x 1)
(~> x (add! 1 #:return-self? #t) (mul! 2 #:return-self? #t))
x
]

@section{Arithmetic in place}

@deftogether[(@defproc[(add! [t tensor?]
                             [other (or/c tensor? real?)]
                             [#:alpha alpha real? 1]
                             [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(sub! [t tensor?]
                             [other tensor?]
                             [#:alpha alpha real? 1]
                             [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(mul! [t tensor?]
                             [other (or/c tensor? real?)]
                             [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)])]{
Adds @racket[alpha] times @racket[other], subtracts it, or multiplies by
@racket[other], broadcasting @racket[other] to @racket[t]. An integer tensor
refuses a float operand, and a bool tensor an integer one. @racket[sub!]
takes no bool tensor.

@torch-examples[
(define x (tensor '(1.0 2.0)))
(add! x (tensor '(1.0 1.0)) #:alpha 10)
x
(eval:error (add! (tensor '(1 2)) 1.5))
]}

@defproc[(sin! [t tensor?]
               [#:return-self? return-self? boolean? #f])
         (or/c void? tensor?)]{
The sine of each element of a float tensor.

@torch-examples[(sin! (tensor '(0.0 1.0)) #:return-self? #t)]}

@defproc[(unsqueeze! [t tensor?] [dim exact-integer?]
                     [#:return-self? return-self? boolean? #f])
         (or/c void? tensor?)]{
Gives @racket[t] the shape of @racket[(unsqueeze t dim)]; the one op here that
changes a shape.}

@deftogether[(@defproc[(addcmul! [t tensor?] [a tensor?] [b tensor?]
                                 [#:value value real? 1]
                                 [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(addcdiv! [t tensor?] [a tensor?] [b tensor?]
                                 [#:value value real? 1]
                                 [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(lerp! [t tensor?] [end tensor?] [weight tensor?]
                              [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)])]{
@racket[addcmul!] adds @racket[value] times @racket[a] times @racket[b], and
@racket[addcdiv!] @racket[value] times @racket[a] over @racket[b].
@racket[lerp!] moves @racket[t] toward @racket[end] by the fraction
@racket[weight], elementwise: a running average in one step.

@torch-examples[
(define average (tensor '(0.0 0.0)))
(lerp! average (tensor '(4.0 2.0)) (tensor 0.25))
average
]}

@section{Filling and copying}

@deftogether[(@defproc[(fill! [t tensor?]
                              [value (or/c real? boolean? tensor?)]
                              [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(zero! [t tensor?]
                              [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)])]{
Writes @racket[value] everywhere: a real or a boolean under
@racket[fill-value/c], or a tensor without dimensions. @racket[zero!] writes zero.

@torch-examples[(fill! (empty-tensor 2 1 #:dtype 'int64) 7 #:return-self? #t)]}

@defproc[(copy! [t tensor?] [source tensor?]
                [#:return-self? return-self? boolean? #f])
         (or/c void? tensor?)]{
Writes @racket[source]'s values into @racket[t], broadcasting
@racket[source] to @racket[t]'s shape and converting its device and dtype to
@racket[t]'s; @tt{Tensor.copy_}. When both tensors are sparse gradients and
their sizes differ, PyTorch resizes @racket[t] instead, and @racket[shape]
still answers its old size.

@torch-examples[
(define x (zeros 2 3))
(copy! x (tensor '(1.0 2.0 3.0)))
x
]}

@section{Selected elements}

@deftogether[(@defproc[(index-copy! [t tensor?] [dim exact-integer?]
                                    [index tensor?] [source tensor?]
                                    [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(index-add! [t tensor?] [dim exact-integer?]
                                   [index tensor?] [source tensor?]
                                   [#:alpha alpha real? 1]
                                   [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(index-fill! [t tensor?] [dim exact-integer?]
                                    [index tensor?] [value real?]
                                    [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)])]{
Writes the slices of @racket[t] along @racket[dim] that @racket[index], an
int64 vector, names: with @racket[source]'s, with @racket[alpha] times
@racket[source]'s added, or with @racket[value]. @racket[index-add!] takes int32
too.

@torch-examples[
(index-add! (zeros 3) 0 (tensor '(2 2)) (tensor '(1.0 5.0)) #:return-self? #t)
]}

@deftogether[(@defproc[(scatter! [t tensor?] [dim exact-integer?]
                                 [index tensor?] [src (or/c tensor? real? boolean?)]
                                 [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(scatter-add! [t tensor?] [dim exact-integer?]
                                     [index tensor?] [src tensor?]
                                     [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)])]{
Writes or adds each element of @racket[src] at the place @racket[index] gives
along @racket[dim]: the inverse of @racket[gather]. @racket[index] is int64 or
int32 and has @racket[t]'s rank, as for @racket[scatter].

@torch-examples[(scatter! (zeros 2 3) 1 (tensor '((2) (0))) 1 #:return-self? #t)]}

@deftogether[(@defproc[(masked-fill! [t tensor?] [mask tensor?] [value real?]
                                     [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)]
              @defproc[(masked-scatter! [t tensor?] [mask tensor?] [source tensor?]
                                        [#:return-self? return-self? boolean? #f])
                       (or/c void? tensor?)])]{
Writes @racket[value], or @racket[source]'s elements in order, wherever the
@racket['bool] @racket[mask] holds.

@torch-examples[
(define x (tensor '(-1.0 2.0 -3.0)))
(masked-fill! x (< x 0) 0 #:return-self? #t)
]}

@racket[uniform!] and @racket[normal!], the random fills, take
@racket[#:return-self?] too.
