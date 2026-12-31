#lang scribble/manual

@(require torch/scribblings/labels
          (for-label torch/data/loader
                     (only-in torch/vision/vgg vgg16-features)))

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
@script{polynomial}. @envvar{RKTORCH_NAMES_DIR} moves the surnames' cache. What an
original moves to an accelerator, its script moves too, when there is one.

Each has a PyTorch twin under @filepath{examples/python/tutorials/}; from one seed
the two reach the same losses. @script{polynomial}'s dynamic net has no twin: its
random number of terms comes from Racket's own generator.

@section[#:tag "tutorials-differences"]{What differs}

@itemlist[
 @item{@tt{torch.autograd.Function}: there are no user-defined gradients yet
       (@issue[318]), so @script{polynomial} ports seven of its original's eight
       programs.}
 @item{@tt{out=c}: @racket[(copy! c (|@| a b))] writes a result into a tensor.}
 @item{NumPy, and the memory a tensor shares with an array: @racket[tensor] and
       @racket[tensor->list] copy Racket lists and vectors.}
 @item{@tt{random_split}: @script{names} cuts a @racket[randperm] in two
       (@issue[780]).}
 @item{@tt{dataset.classes}: the fields of a @racket[define-dataset] are private
       to it (@issue[781]), so @script{names} finds its classes with a
       function.}
 @item{@tt{torch.save(model)}: @racket[save-state!] writes the state dict, which
       @racket[load-state!] reads into a model built by the same code.}
 @item{The pretrained @tt{vgg16} that @script{basics}' original saves and loads:
       the script saves the network it trained, as @racket[vgg16-features] has the
       convolutions only.}
 @item{@tt{pd.read_csv}: @script{basics} splits the lines itself. The first one is
       a header, as for pandas, though the original's listing shows none.}
 @item{@tt{print(model)}: a layer prints as a procedure (@issue[782]);
       @racket[in-named-parameters] lists what is in it, and
       @racket[model-summary] prints a table of it before a @racket[fit].}
 @item{@tt{loss_batch} and @tt{fit}, which @script{nn}'s original writes by hand:
       @racket[define-trainer] and @racket[fit]. Its @tt{WrappedDataLoader} is the
       @racket[#:collate] of a @racket[dataloader].}
 @item{The losses @script{nn} prints are of the whole validation set after each
       stage. The first stages of its original print the last minibatch's.}
 @item{The pickled MNIST of @script{nn}'s original: the same images come
       from @racketmodname[torch/vision/mnist].}
 @item{The plots.}]
