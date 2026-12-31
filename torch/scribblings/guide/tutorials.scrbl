#lang scribble/manual

@(require torch/scribblings/labels
          (for-label torch/data/loader))

@(define (pytorch path . text)
   (apply hyperlink (string-append "https://docs.pytorch.org/tutorials/" path ".html") text))

@(define (script name)
   (hyperlink (string-append "https://github.com/bkc39/rktorch/blob/master/examples/tutorials/"
                             name ".rkt")
              (filepath (string-append name ".rkt"))))

@(define (issue n)
   (hyperlink (format "https://github.com/bkc39/rktorch/issues/~a" n) (format "#~a" n)))

@title[#:tag "tutorials"]{PyTorch's tutorials}

Five of PyTorch's own tutorials, ported as scripts under
@filepath{examples/tutorials/}. Each follows its original section by section, so
the two read side by side.

@tabular[#:sep @hspace[2]
         #:style 'boxed
         #:row-properties '(bottom-border ())
         (list (list @bold{Script} @bold{Tutorial} @bold{Data})
               (list @script{tensors}
                     @pytorch["beginner/introyt/tensors_deeper_tutorial"]{Introduction to PyTorch Tensors}
                     "none")
               (list @script{basics}
                     @pytorch["beginner/basics/intro"]{Learn the Basics}
                     "Fashion-MNIST")
               (list @script{nn}
                     @pytorch["beginner/nn_tutorial"]{What is torch.nn really?}
                     "MNIST")
               (list @script{polynomial}
                     @pytorch["beginner/pytorch_with_examples"]{Learning PyTorch with Examples}
                     "none")
               (list @script{names}
                     @pytorch["intermediate/char_rnn_classification_tutorial"]{Classifying Names with a Character-Level RNN}
                     "20,074 surnames"))]

From a checkout, a script runs the tutorial in full, and its tests run on small
committed data:

@verbatim|{
racket examples/tutorials/nn.rkt
EPOCHS=1 racket examples/tutorials/names.rkt
raco test examples/tutorials/
}|

@envvar{EPOCHS} shortens @script{basics}, @script{nn} and @script{names}, whose
data is downloaded once (@secref["downloads"]), and @envvar{STEPS} shortens
@script{polynomial}. Each has a PyTorch twin under
@filepath{examples/python/tutorials/}; from one seed the two reach the same losses.

@section[#:tag "tutorials-differences"]{What does not port}

@itemlist[
 @item{@tt{torch.autograd.Function}: there are no user-defined gradients yet
       (@issue[318]), so @script{polynomial} ports seven of its original's eight
       programs.}
 @item{@tt{out=c}: @racket[(copy! c (|@| a b))] writes a result into a tensor.}
 @item{NumPy, and the memory a tensor shares with an array: @racket[tensor] and
       @racket[tensor->list] copy Racket lists and vectors.}
 @item{@tt{random_split}: @script{names} cuts a @racket[randperm] in two
       (@issue[87]).}
 @item{@tt{dataset.classes}: the fields of a @racket[define-dataset] are private
       to it (@issue[747]), so @script{names} finds its classes with a
       function.}
 @item{@tt{torch.save(model)}: @racket[save-state!] writes the state dict, which
       @racket[load-state!] reads into a model built by the same code.}
 @item{@tt{print(model)}: a layer prints as a procedure;
       @racket[in-named-parameters] lists what is in it.}
 @item{The pickled MNIST of @script{nn}'s original: the same images come
       from @racketmodname[torch/vision/mnist].}
 @item{The plots.}]
