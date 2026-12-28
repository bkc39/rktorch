#lang scribble/manual

@(require (only-in racket/list add-between)
          (only-in torch/private/exports export-names)
          "common.rkt"
          torch/scribblings/labels)

@(define generated-eval (make-base-eval))

@(define generated-names
   (add-between (map (lambda (name) (tt (symbol->string name))) (export-names 'torch/generated))
                " "))

@title[#:tag "generated"]{The generated tier}

@defmodule[torch/generated #:no-declare]

The ATen operators the generator binds, under their PyTorch names:
@tt{special_i0} is @tt{special-i0}, the overload @tt{sum.dim_IntList} is
@tt{sum-dim-intlist}, and an in-place @tt{add_} ends in @tt{!}. A name that
@racketmodname[racket/base] exports ends in @tt{-tensor}. Many names are also
@racketmodname[torch]'s, so require it with a prefix.

@examples[#:eval generated-eval
  (require torch (prefix-in g: torch/generated))
  (g:special-i0 (tensor '(0.0 1.0 2.0)))
  (g:cumsum (tensor '(1 2 3)) 0 #f)]

This tier has no contracts and no stable names. Arguments are positional and
all required, in the schema's order, defaults included. @racket[#f] is an
absent optional argument. @racket['()] is an empty list and @racket[#f] an
absent one. An op with several results returns multiple values.

For a @tt{Scalar} argument an exact integer reaches PyTorch as an integer and
any other real as a float, so the result's dtype is PyTorch's:

@examples[#:eval generated-eval #:label #f
  (dtype (g:add-scalar (tensor '(1 2 3)) 10 1))
  (dtype (g:add-scalar (tensor '(1 2 3)) 10.0 1))]

A @tt{Scalar} argument refuses booleans and exact integers outside 64 bits:
write @racket[1] or @racket[0]. A @tt{float} argument takes a flonum:
@racket[(g:dropout x 0.0 #t)], not @racket[(g:dropout x 0 #t)].

Some operators need a device or a tensor layout, and say so when called. The
arguments of each are in
@hyperlink["https://docs.pytorch.org/docs/stable/"]{PyTorch's documentation}.

A @tt{str} argument is a string and a @tt{MemoryFormat} is a symbol such as
@racket['channels-last]. An op that returns a list of tensors returns a list:

@examples[#:eval generated-eval #:label #f
  (g:einsum "ij,jk->ik" (list (ones 2 3) (ones 3 2)) #f)
  (map shape (g:split-tensor (ones 5 2) 2 0))]

An error message that quotes a string stops at the first NUL in it.

Each view in such a list is charged in full (see @racket[native-memory-use]),
so splitting a tensor many ways can start a pressure collection early.

@section[#:tag "generated-index"]{Names}

@nested[#:style 'inset]{@generated-names}
