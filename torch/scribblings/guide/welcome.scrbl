#lang scribble/manual
@(require torch/scribblings/common
          torch/scribblings/labels)

@title[#:tag "guide-welcome"]{Welcome to rktorch}

If you know PyTorch, most of what you know transfers: the dtypes, the
broadcasting rules, the autograd engine and the kernels are the same ones.
This chapter covers what is different --- how the library is spelled in
Racket --- before the rest of the guide gets to work.

@section[#:tag "welcome-first"]{A first tensor}

@racket[tensor] builds one from ordinary Racket data. A list of lists is a
matrix, and the printed form is PyTorch's:

@torch-examples[
(require torch)
(tensor '((1 2) (3 4)))
]

The library infers the element type from the data, the way PyTorch does ---
integers give an integer tensor, decimals give a single-precision float one:

@torch-examples[
(dtype (tensor '((1 2) (3 4))))
(dtype (tensor '(1.0 2.0)))
]

@section[#:tag "welcome-two-surfaces"]{Two surfaces, two casings}

rktorch mirrors PyTorch's split between @emph{functional} operations and
@emph{layer} constructors, and uses case to keep them apart:

@itemlist[

 @item{lowercase names on @racketmodname[torch] are functions on tensors ---
 @racket[relu], @racket[matmul], @racket[sum] --- mirroring @tt{torch.relu}
 and friends.}

 @item{PascalCase names on @racketmodname[torch/nn] are layer constructors
 --- @racket[Linear], @racket[Conv2d], @racket[Sequential] --- mirroring
 @tt{torch.nn}'s classes.}

]

Because the casings differ, @racket[(require torch torch/nn)] never
collides: no prefix and no @racket[except-in] are needed.

@section[#:tag "welcome-shadowing"]{Shadowed names stay safe}

A handful of tensor operations share names with @racketmodname[racket/base]
--- @racket[abs], @racket[cos], @racket[exp], @racket[log], @racket[sin],
@racket[sqrt], @racket[max], @racket[min], @racket[sort], @racket[length],
and the arithmetic and ordering operators. rktorch provides these as @emph{generic}
operations: a tensor argument goes to libtorch, and anything else falls
through to the binding @racketmodname[racket/base] would have given you.

So requiring the library never breaks the numeric code already in your
module:

@torch-examples[
(+ 1 2)
(+ (tensor '(1 2 3)) (tensor '(10 20 30)))
(+ (tensor '(1 2 3)) 10)
]

The first is @racketmodname[racket/base]'s @racket[+] on two numbers. The
second dispatches to tensor addition. The third broadcasts the scalar
across the tensor.

@margin-note{The third result is still @racket['int64], as in PyTorch. Adding
@racket[10.0] gives @racket['float32].}

@margin-note{@racket[(require torch)] shadows some of
@racketmodname[racket]'s names with ones that also take tensors; see
@secref["imports"].}

@section[#:tag "welcome-gpu"]{Running on a GPU}

On an Apple-silicon Mac the library that comes with @tt{torch} already runs on
the GPU. On x86_64 Linux it runs on the CPU, and an NVIDIA GPU takes a second
package, which is not published yet; @secref["cuda-library"] says when
@racketmodname[torch] uses it.

@section[#:tag "welcome-next"]{Where to go next}

@secref["guide-tensors"] covers building tensors and operating on them.
@secref["guide-autograd"] introduces the gradients that make training possible,
@secref["guide-layers"] the models that hold parameters, and
@secref["guide-training"] the loop that fits one to data.
