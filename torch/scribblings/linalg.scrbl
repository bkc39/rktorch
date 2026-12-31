#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Linear algebra}

@defmodule[torch #:link-target? #f]

@defproc[(bmm [a tensor?] [b tensor?]) tensor?]{
The matrix products of two batches, @tt{[B n k]} by @tt{[B k m]}. Unlike
@racket[matmul], it does not broadcast.

@torch-examples[(shape (bmm (ones 5 2 3) (ones 5 3 4)))]}

@defproc[(outer [a tensor?] [b tensor?]) tensor?]{
Every product of an element of the vector @racket[a] by one of @racket[b].

@torch-examples[(outer (tensor '(1 2)) (tensor '(1 2 3)))]}

@defproc[(linalg-cross [a tensor?] [b tensor?] [dim exact-integer? -1]) tensor?]{
The cross product along @racket[dim], whose length is 3.

@torch-examples[(linalg-cross (tensor '(1 0 0)) (tensor '(0 1 0)))]}

@deftogether[(@defproc[(linalg-det [a tensor?]) tensor?]
              @defproc[(linalg-inv [a tensor?]) tensor?])]{
The determinant and the inverse of a square float32 or float64 matrix, or of
each in a batch. @racket[linalg-inv] raises @racket[exn:fail] on a singular
matrix. In a @racket[with-autocast] on the CPU, @racket[linalg-inv],
@racket[linalg-solve] and @racket[linalg-svd] take float16 and bfloat16 too, and
answer float32.

@torch-examples[
(define a (tensor '((2.0 1.0) (1.0 3.0))))
(linalg-det a)
(linalg-inv a)
]}

@defproc[(linalg-solve [a tensor?] [b tensor?] [#:left? left? boolean? #t]) tensor?]{
The @tt{x} for which @tt{a @"@" x} is @racket[b], or @tt{x @"@" a} with
@racket[#:left? #f]. @racket[b] is a vector or a matrix, or a batch of either.
Prefer it to multiplying by @racket[linalg-inv].

@torch-examples[(linalg-solve (tensor '((2.0 1.0) (1.0 3.0))) (tensor '(1.0 2.0)))]}

@defproc[(linalg-svd [a tensor?] [#:full-matrices? full-matrices? boolean? #t])
         (values tensor? tensor? tensor?)]{
The singular value decomposition: @tt{U}, the singular values in descending
order, and @tt{Vh}, with @tt{a = U diag(S) Vh}. @tt{U} and @tt{Vh} are square,
or cut to the number of singular values with @racket[#:full-matrices? #f]. Their
signs are arbitrary, and their gradient is NaN where two singular values are
equal.

@torch-examples[
(define-values (u s vh) (linalg-svd (tensor '((3.0 0.0) (0.0 2.0) (0.0 0.0)))
                                    #:full-matrices? #f))
s
(|@| (* u s) vh)
]}

@defproc[(einsum [equation string?] [operand tensor?] ...+) tensor?]{
Einstein summation: a letter names a dimension, one that the output leaves out
is summed, and @litchar{...} stands for the rest. The operands may also be one
list. Their dtypes promote, but where a product is also summed, as in a matrix
product, its two factors need one dtype.

@torch-examples[
(define m (tensor '((1.0 2.0) (3.0 4.0))))
(einsum "ij,j->i" m (tensor '(1.0 10.0)))
(einsum "ii" m)
(einsum "...ij->...ji" m)
]}
