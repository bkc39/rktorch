#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels)

@title{Reductions}

@defmodule[torch #:link-target? #f]

A @racket[dim] of @racket[#f] is every dimension; an integer is one and a list
several, counted from the end when negative. An empty list is every dimension
too, except to @racket[all] and @racket[tensor-any].
@racket[#:keepdim?] keeps each reduced dimension with length one.

@section{Sums, products and moments}

@deftogether[(@defproc[(sum [t tensor?]
                            [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                            [#:keepdim? keepdim? boolean? #f]
                            [#:dtype dtype (or/c #f dtype/c) #f])
                       tensor?]
              @defproc[(mean [t tensor?]
                             [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                             [#:keepdim? keepdim? boolean? #f]
                             [#:dtype dtype (or/c #f dtype/c) #f])
                       tensor?])]{
The sum or mean of every element, or along @racket[dim]. An integer or bool
tensor sums to int64; @racket[mean] needs a float dtype, the tensor's or
@racket[#:dtype].

@torch-examples[
(define m (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0))))
(sum m)
(sum m 1)
(mean m 0 #:keepdim? #t)
]}

@defidform[Σ]{
A terse alias for @racket[sum].

@torch-examples[(item (Σ (tensor '(1 2 3))))]}

@defproc[(prod [t tensor?]
               [dim (or/c #f exact-integer?) #f]
               [#:keepdim? keepdim? boolean? #f]
               [#:dtype dtype (or/c #f dtype/c) #f])
         tensor?]{
The product of every element, or along one dimension. @racket[#:keepdim?]
needs a @racket[dim].

@torch-examples[(prod (tensor '((1 2 3) (4 5 6))) 1)]}

@deftogether[(@defproc[(std [t tensor?]
                            [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                            [#:correction correction real? 1]
                            [#:keepdim? keepdim? boolean? #f])
                       tensor?]
              @defproc[(var [t tensor?]
                            [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                            [#:correction correction real? 1]
                            [#:keepdim? keepdim? boolean? #f])
                       tensor?])]{
The standard deviation or variance of a float tensor: the squared distances
from the mean, over their number less @racket[correction]. One element gives
NaN, and libtorch warns on each such call.

@torch-examples[
(std (tensor '(1.0 2.0 3.0 4.0)))
(var (tensor '(1.0 2.0 3.0 4.0)) #:correction 0)
]}

@defproc[(logsumexp [t tensor?]
                    [dim (or/c exact-integer? (non-empty-listof exact-integer?))]
                    [#:keepdim? keepdim? boolean? #f])
         tensor?]{
The logarithm of the summed exponentials along @racket[dim], without the
overflow.

@torch-examples[(logsumexp (tensor '(1000.0 1000.0)) 0)]}

@defproc[(cumsum [t tensor?]
                 [dim exact-integer?]
                 [#:dtype dtype (or/c #f dtype/c) #f])
         tensor?]{
The running sum along @racket[dim].

@torch-examples[(cumsum (tensor '((1 2 3) (4 5 6))) 1)]}

@section{Largest and smallest}

These refuse a dimension of size zero.

@deftogether[(
@defproc*[([(max [t tensor?]) tensor?]
           [(max [t tensor?] [dim exact-integer?] [#:keepdim? keepdim? boolean? #f])
            (values tensor? tensor?)]
           [(max [t tensor?] [other tensor?]) tensor?]
           [(max [x real?] ...+) real?])]
@defproc*[([(min [t tensor?]) tensor?]
           [(min [t tensor?] [dim exact-integer?] [#:keepdim? keepdim? boolean? #f])
            (values tensor? tensor?)]
           [(min [t tensor?] [other tensor?]) tensor?]
           [(min [x real?] ...+) real?])])]{
The largest or smallest element. With a dimension, the extrema along it and
their int64 indices, as two values; with a second tensor, @racket[maximum] or
@racket[minimum]; on reals, @racketmodname[racket/base]'s own. NaN wins, and
the first of equal elements is indexed.

@torch-examples[
(define m (tensor '((1.0 9.0 3.0) (7.0 2.0 4.0))))
(max m)
(max m 1)
(define-values (least where) (min m 0 #:keepdim? #t))
where
]}

@deftogether[(
@defproc*[([(argmax [t tensor?]
                    [dim (or/c #f exact-integer?) #f]
                    [#:keepdim? keepdim? boolean? #f])
            tensor?]
           [(argmax [f (-> any/c real?)] [lst (and/c pair? list?)]) any/c])]
@defproc*[([(argmin [t tensor?]
                    [dim (or/c #f exact-integer?) #f]
                    [#:keepdim? keepdim? boolean? #f])
            tensor?]
           [(argmin [f (-> any/c real?)] [lst (and/c pair? list?)]) any/c])])]{
The int64 index of the largest or smallest element: into the flattened tensor,
or along @racket[dim]. On a procedure and a list, @racketmodname[racket/list]'s
own.

@torch-examples[
(argmax (tensor '((1.0 9.0 3.0) (7.0 2.0 4.0))) 1)
(argmin (tensor '((1.0 9.0 3.0) (7.0 2.0 4.0))))
]}

@deftogether[(@defproc[(amax [t tensor?]
                             [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                             [#:keepdim? keepdim? boolean? #f])
                       tensor?]
              @defproc[(amin [t tensor?]
                             [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                             [#:keepdim? keepdim? boolean? #f])
                       tensor?])]{
The largest or smallest along several dimensions, without indices. Equal
extrema share the gradient, where @racket[max] along a dimension sends it all
to the first.

@torch-examples[(amax (tensor '((1.0 9.0 3.0) (7.0 2.0 4.0))) '(0 1))]}

@section{Norms}

@defproc[(linalg-vector-norm [t tensor?]
                             [ord real? 2]
                             [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                             [#:keepdim? keepdim? boolean? #f]
                             [#:dtype dtype (or/c #f dtype/c) #f])
         tensor?]{
The @racket[ord]-norm of a float tensor, taken as a vector. @racket[+inf.0]
gives the largest absolute value, @racket[-inf.0] the smallest, and
@racket[0] the number of nonzero elements.

@torch-examples[
(linalg-vector-norm (tensor '(3.0 -4.0)))
(linalg-vector-norm (tensor '((3.0 -4.0) (0.0 2.0))) 1 1)
]}

@defproc[(norm [t tensor?]
               [p (or/c 'fro real?) 'fro]
               [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
               [#:keepdim? keepdim? boolean? #f]
               [#:dtype dtype (or/c #f dtype/c) #f])
         tensor?]{
@racket[linalg-vector-norm], @racket['fro] being 2. PyTorch advises
@racket[linalg-vector-norm] in new code.

@torch-examples[(norm (tensor '((3.0 0.0) (0.0 4.0))))]}

@section{Truth}

@deftogether[(@defproc[(all [t tensor?]
                            [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                            [#:keepdim? keepdim? boolean? #f])
                       tensor?]
              @defproc[(tensor-any [t tensor?]
                                   [dim (or/c #f exact-integer? (listof exact-integer?)) #f]
                                   [#:keepdim? keepdim? boolean? #f])
                       tensor?])]{
Whether every element, or any, is nonzero: a bool tensor, or a uint8 one from
uint8. @racket['()] reduces nothing. Python's @tt{torch.any} is
@racket[tensor-any], since @racketmodname[racket/contract] has @racket[any].

@torch-examples[
(define m (> (tensor '((1 0) (0 0))) 0))
(tensor-any m 1)
(positive? (item (tensor-any m)))
]

@racket[item] of the result is @racket[1.0] or @racket[0.0], and both are true
in Racket, so test it with @racket[positive?].}
