#lang scribble/manual

@(require torch/scribblings/common
          torch/scribblings/labels
          (for-label (only-in ffi/unsafe/atomic start-atomic)
                     (only-in net/url-connect current-https-protocol)
                     (only-in openssl
                              ssl-default-verify-sources ssl-make-client-context)
                     torch/data/loader
                     torch/vision/augment
                     torch/vision/transforms
                     torch/vision/weights))

@title{Datasets and loaders}

@defmodule[torch/data/loader]

The data pipeline is PyTorch's, without the class hierarchy: a
@deftech{dataset} answers a length and an item per index, a
@deftech{loader} cuts a sequence of indices into batches, and a
@deftech{collate} turns a batch of items into the tensors a training step
takes. One traversal of a loader is one epoch.

@racketblock[
(define loader
  (dataloader (tensor-dataset xs ys)
              #:batch-size 64 #:shuffle? #t
              #:generator (make-generator 0)))
(for* ([epoch (in-range 3)]
       [(xb yb) (in-dataloader loader)])
  (train-step! xb yb))
]

@section{Datasets}

@defform[(define-dataset name (field ...) clause ...)
         #:grammar
         ([field id
                 [id default-expr]
                 (code:line keyword id)
                 (code:line keyword [id default-expr])]
          [clause (code:line #:init (formal ...) init-body ...)
                  (code:line #:init (formal ... #:rest rest-id) init-body ...)
                  (code:line #:init (formal ... . rest-id) init-body ...)
                  (code:line #:length length-expr)
                  (code:line #:ref (index-id) body ...+)
                  (code:line #:batch (indices-id collate-id) body ...+)
                  (code:line #:device device-expr)
                  (code:line #:contract contract-expr)
                  (code:line #:predicate id)]
          [formal id
                  [id default-expr]
                  (code:line keyword id)
                  (code:line keyword [id default-expr])])
         #:contracts ([contract-expr contract?])]{

Defines a map-style dataset: a constructor @racket[name], a predicate
@racket[name?], and a structure with one slot per @racket[field] that
implements @racket[gen:dataset]. The clauses are the methods of a
@tt{Dataset} subclass, with every field in scope: @racket[#:init] is
@tt{__init__}, @racket[#:length] is @tt{__len__}, and @racket[#:ref] is
@tt{__getitem__}, returning the item at @racket[index-id] as one value per
field. Both are required.

@racketblock[
(define-dataset squares (n)
  #:init (n)
  #:length n
  #:ref (i) (values (full (* i i) 2 #:dtype 'float32) (tensor i)))
]

@racket[#:init]'s @racket[formal]s are the constructor's arguments, in the
grammar of @racket[define]. Every field starts as @racket[#f], or as the
argument of the same name when a formal shares it, and @racket[init-body]
assigns fields with @racket[set!]. Without @racket[#:init], the fields are
themselves the constructor formals.

@racket[#:batch] replaces the default batch, which fetches each item with
@racket[#:ref] and hands the list of items to @racket[collate-id]; use it
when a whole batch is one native op, as @racket[tensor-dataset] does.
@racket[indices-id] is an @racket[indices/c], a list or an int64 tensor;
@racket[indices->list] reads either. @racket[#:device] answers
@racket[dataset-device], @racket[#f] by default; it needs @racket[#:batch],
because a loader then hands @racket[#:batch] an index tensor resident on
that device, which the default batch could only read back with a copy
per batch.

@racket[#:contract] provides the constructor under @racket[contract-expr]
and the predicate under its lowercase name, or the @racket[#:predicate]
one, as @racket[define-layer] does; without it nothing is exported.
}

@defthing[gen:dataset any/c]{
The generic interface a @racket[define-dataset] structure implements, with
methods @racket[dataset-length], @racket[dataset-ref],
@racket[dataset-batch], and @racket[dataset-device]. A structure written
by hand implementing the first two gets the other two by default.
}

@defproc[(indices->list [indices indices/c])
         (non-empty-listof exact-nonnegative-integer?)]{
The indices of a batch as a list, whether a loader handed them over as a
list or as an int64 tensor.
}

@defthing[indices/c contract?]{
A non-empty list of natural numbers, or a non-empty rank-one int64 tensor.
The tensor's elements are not read: a loader cuts them from a permutation,
possibly on a device, and reading them back would wait on it every batch.
}

@defthing[collate/c contract?]{
A procedure from a non-empty list of items, each a list of fields, to the
batch's values.
}

@defproc[(dataset-device [ds dataset?]) (or/c device? #f)]{
Where the dataset's batches live, or @racket[#f] when it has no single
device. A loader moves each epoch's permutation there once, so no batch
waits on a host-to-device copy. The default is @racket[#f]; a
@racket[tensor-dataset] answers its first tensor's device.
}

@defproc[(dataset? [v any/c]) boolean?]{
Recognises values implementing @racket[gen:dataset].
}

@defproc[(dataset-length [ds dataset?]) exact-nonnegative-integer?]{
The number of items; @racket[length] answers the same for a dataset
written with @racket[define-dataset].
}

@defproc[(dataset-ref [ds dataset?] [i exact-nonnegative-integer?]) any]{
The item at @racket[i], below the length, as one value per field, as
@tt{dataset[i]} in PyTorch returns a tuple.
}

@defproc[(dataset-batch [ds dataset?]
                        [indices indices/c]
                        [collate collate/c])
         any]{
The batch at @racket[indices], as values. @racket[indices] is a non-empty
list of natural numbers below the length, or a non-empty rank-one int64
tensor when a loader cuts it from a permutation.
}

@defproc[(tensor-dataset [t tensor?] [more tensor?] ...) tensor-dataset?]{
A dataset over one or more tensors of rank at least one sharing their
first dimension and their device, as @tt{TensorDataset}, written with
@racket[define-dataset]: item @racket[i] is @racket[(select t 0 i)] per
tensor. Anything else is a contract violation blamed on the caller.
With @racket[default-collate], its batches never go through items: a
contiguous ascending run of indices is a @racket[narrow] of each tensor,
and any other run is one @racket[index-select] with the indices on the
tensor's device. Keep the tensors on the training device and a batch costs
no host copy. A custom collate sees the items, as @tt{collate_fn} does.
}

@defproc[(tensor-dataset? [v any/c]) boolean?]{
Recognises the result of @racket[tensor-dataset].
}

@defproc[(default-collate [items (non-empty-listof (non-empty-listof tensor?))])
         any]{
@tt{default_collate} for tensor fields: one @racket[stack] per field, as
values. Every item must carry the same fields, each of one shape on one
device.
}

@defproc[(default-collate? [v any/c]) boolean?]{
Recognises @racket[default-collate] however it arrived, through any number
of contract boundaries. A @racket[#:batch] body that computes the default
batch natively asks this before taking its fast path, and hands the items
to any other collate.
}

@section{Loaders}

@defproc[(dataloader [ds dataset?]
                     [#:batch-size batch-size exact-positive-integer? 1]
                     [#:shuffle? shuffle? boolean? #f]
                     [#:drop-last? drop-last? boolean? #f]
                     [#:collate collate (-> (non-empty-listof list?) any)
                      default-collate]
                     [#:generator generator (or/c cpu-generator/c #f) #f]
                     [#:workers workers exact-nonnegative-integer? 0]
                     [#:prefetch prefetch exact-positive-integer? 2])
         dataloader?]{
A loader over @racket[ds], as @tt{DataLoader(ds, batch_size, shuffle,
drop_last, collate_fn, generator, num_workers, prefetch_factor)}. With
@racket[workers] at 0, batches are built on the calling thread when they
are asked for. A shuffled loader
needs a non-empty dataset within @racket[size/c], as @tt{RandomSampler}
and @racket[randperm] do; an empty one may still be traversed in order. Every traversal
draws what one @tt{DataLoader} iterator draws, in its order. With
@racket[generator], every draw comes from it: one @racket[draw-seed] when
the traversal starts, shuffled or not; with @racket[#:shuffle?] the
permutation when the first batch is asked for, and once it is used up the trailing permutation its sampler
discards, before a final partial batch or else when the traversal is
exhausted. A traversal abandoned early leaves the stream where PyTorch's
would. The stream continues across traversals, so
@racket[(make-generator s)] here and
@tt{torch.Generator().manual_seed(s)} there yield the same batch order
epoch after epoch. Without a generator, each traversal draws its seeds
from @racket[(current-generator)], the global stream unless parameterized,
the way @tt{RandomSampler} draws from torch's default generator; with
@racket[#:shuffle?] one of them seeds a fresh sampler generator, which draws
that traversal's permutations. So parameterizing @racket[current-generator]
to @racket[g] is not passing @racket[g] as @racket[#:generator], just as
setting torch's default generator is not passing @tt{generator=g}.
Without @racket[#:shuffle?] the batches are the items in order,
and a batch size equal to the length yields the dataset's own tensors.

With @racket[workers] above 0, each traversal starts that many parallel
threads, and batch @racket[j] is built by worker
@racket[(modulo j workers)]. Worker @racket[k] runs with
@racket[current-generator] set to @racket[(make-generator (+ s k))], where
@racket[s] is the traversal's @racket[draw-seed], and with its own
@racket[current-pseudo-random-generator] seeded from the same number, as
PyTorch seeds a worker. Batches arrive in order. At most
@racket[(* workers prefetch)] batches are requested ahead of the one being
consumed, so the sampler draws as PyTorch's multi-process iterator does: the
permutation when the traversal starts, the trailing one when its request is
made. A batch whose construction raises raises again when the traversal
reaches it, as does a batch whose worker exited without building it; the
traversal then stops its workers, lets go of the batches they built ahead,
and raises the same value for every later batch. A worker builds nothing after a batch it failed to build, and a
failure in requesting the batches ahead, such as in drawing the trailing
permutation, fails the traversal the same way at the batch just received.
A break while waiting for a batch leaves the batch to the next
request. The workers stop when the traversal is exhausted, when starting it
raises after they have started, when the
custodian current at the traversal's start shuts down, or once the loop that
held the traversal has let it go and a collection runs. When a traversal is
exhausted, and whenever one the trainer runs ends, it waits once for each worker to exit, for up to 5
seconds, PyTorch's @tt{MP_STATUS_CHECK_INTERVAL}, as PyTorch's iterator
joins its workers when it shuts them down; a worker still building a batch finishes it first, and
one that is still running after the wait is left to stop on its own. Workers build CPU
tensors, so @racket[ds] must not be on an accelerator, and a batch raises at
its position when one of its values holds an accelerator tensor, itself or
inside the pairs, vectors, boxes, hash tables, and transparent or prefab
structures a collate returns. @racket[#:prefetch]
needs @racket[workers] above 0. A dataset's @racket[#:ref] and
@racket[#:batch], and @racket[collate], run in several threads at once, so
any state they share must be synchronized. Each worker is a thread made
with @racket[#:pool 'own]: a native error from one is that call's own, and
the consumer's
@racket[with-autocast] and @racket[with-no-grad] do not reach the batches
workers build. Each worker runs its ops at one intra-op thread
(@secref["intra-op-threads"]), leaving the consumer's count and later
threads' alone; its code in atomic mode, under @racket[start-atomic] or an
@racketmodname[ffi/unsafe/alloc] allocator, runs on the main OS thread at
its count. @secref["loader-limits"] lists what workers do not do.

@torch-examples[
(require racket/sequence torch/data/loader)
(define ds (tensor-dataset (arange 10)))
(define (epoch workers)
  (for/list ([xb (dataloader ds #:batch-size 4 #:shuffle? #t
                             #:generator (make-generator 0)
                             #:workers workers)])
    (tensor->list xb)))
(epoch 2)
(equal? (epoch 0) (epoch 2))
(define-dataset intra-op () #:length 4 #:ref (_i) (num-threads))
(sequence->list (dataloader (intra-op) #:batch-size 2 #:workers 2
                            #:collate values))
]}

@defproc[(dataloader? [v any/c]) boolean?]{
Recognises the result of @racket[dataloader].
}

@defproc[(dataloader-length [loader dataloader?]) exact-nonnegative-integer?]{
The number of batches in a traversal, @tt{len(loader)}; @racket[length]
answers the same.
}

@defproc[(in-dataloader [loader dataloader?]) sequence?]{
One epoch: a sequence of the batches, each as the values its collate
returns, for the @racket[for] forms. A second traversal is a second epoch.
A loader is itself a sequence, so @racket[(for ([(xb yb) loader]) ...)]
is the same epoch, as @tt{for xb, yb in loader} is.
}

@defproc[(in-epochs [loader dataloader?] [n exact-nonnegative-integer?])
         sequence?]{
@racket[n] epochs in one sequence: each element is the epoch number
followed by the batch's values, so @racket[(for ([(epoch xb yb) (in-epochs
loader n)]) ...)] is the nested @racket[for*] over @racket[in-range] and
@racket[in-dataloader] written as one clause. With workers, an epoch starts
its workers when its first batch is asked for; nothing is prefetched across
epochs.
}

@section[#:tag "loader-limits"]{Worker performance and limits}

Workers help when building a batch takes longer than training on it: image
decoding, augmentation, audio features. A dataset already in memory as
tensors is batched fastest at @racket[#:workers 0].

Limits:

@itemlist[
@item{Workers are threads of one process and share its garbage collector, so
      a collection pauses all of them and the training loop. Many small ops
      per item scale worst.}
@item{A @racket[for] loop that stops early cannot tell its traversal, so its
      workers stop only after a collection.}
@item{On Racket 9.1 to 9.3, a place that ends while one of its workers is
      building a batch hangs instead of exiting, a deadlock in Racket
      (@hyperlink["https://github.com/bkc39/rktorch/issues/345"]{#345}).
      Exhaust the traversal before the place ends.}
@item{Workers run outside the consumer's custodian, so a
      @racket[custodian-limit-memory] on it does not cover what they
      allocate.}
@item{Workers build CPU tensors only; move a batch to an accelerator in the
      consumer.}
@item{The default device is one for the whole process, so a
      @racket[default-device] the consumer sets also applies to the workers,
      and a batch can differ from the one @racket[#:workers 0] builds
      (@hyperlink["https://github.com/bkc39/rktorch/issues/194"]{#194}).}
@item{Unlike PyTorch, a @racket[set-num-threads!] in @racket[#:ref] also
      moves the count later threads start at.}
]

@section[#:tag "downloads"]{Downloads}

The datasets and @racket[pretrained-weights] are downloaded on first use into
a cache directory. Over HTTPS the server's certificate and host name are
verified, after a redirect too. A server that fails this check is an error, and
is not retried.

A redirect to plain @tt{http} is followed, as in Python's @tt{urllib}, and is
not verified. What protects the file then is the check before it is cached: a
checksum for the weights and the image and audio datasets, only an end marker
or archive check for the text ones, and your @racket[#:valid?] in
@racket[download-text-cached] and @racket[download-audio-cached].

The trusted authorities are Racket's @racket[ssl-default-verify-sources]: the
system's on Linux, where @envvar{SSL_CERT_FILE} and @envvar{SSL_CERT_DIR}
override them, and the system roots on macOS, which reads neither variable. A
minimal container may have none, and an old system may lack a site's authority;
install or update the @tt{ca-certificates} package.

For a mirror with a self-signed certificate, trust that certificate:

@racketblock[
(require openssl)
(parameterize ([ssl-default-verify-sources (list "mirror.pem")])
  (pretrained-weights 'resnet18-imagenet1k-v1))
]

A @racket[current-https-protocol] other than its default, @racket['auto], is
used as it is, so this turns verification off:

@racketblock[
(require net/url-connect openssl)
(parameterize ([current-https-protocol (ssl-make-client-context 'auto)])
  (pretrained-weights 'resnet18-imagenet1k-v1))
]

@section{Generators}

@defmodule[torch #:link-target? #f]

@defproc[(make-generator [seed seed/c] [#:device device device/c 'cpu])
         generator?]{
A random generator with its own stream on @racket[device],
@tt{torch.Generator(device).manual_seed(seed)}.
The seed is a natural number below @racket[(expt 2 64)], the range the
native generator takes.
Draws from it leave the global stream that @racket[randn] and model
initialisation use untouched, so a seeded shuffle does not perturb seeded
parity elsewhere.
}

@defproc[(generator? [v any/c]) boolean?]{
Recognises the result of @racket[make-generator].
}

@defproc[(generator-device [g generator?]) device?]{
The device @racket[g] draws on.

@torch-examples[(generator-device (make-generator 1))]}

@defthing[cpu-generator/c flat-contract?]{
A generator on the CPU, as @racket[randperm] and @racket[dataloader]
require.
}

@defthing[seed/c flat-contract?]{
A natural number below @racket[(expt 2 64)].
}

@defthing[size/c flat-contract?]{
A natural number below @racket[(expt 2 63)], the native size range.
}

@defproc[(randperm [n size/c]
                   [#:generator generator (or/c generator? #f) #f])
         tensor?]{
An int64 permutation of @racket[0] to @racket[n-1] on the CPU, drawn from
@racket[generator] or else from @racket[(current-generator)], as
@tt{torch.randperm}; that generator must live on the CPU. Drawn
on the CPU whatever the default device, as PyTorch's sampler does, so a
permutation replays across devices.
}

@defproc[(draw-seed [#:generator generator (or/c generator? #f) #f])
         exact-nonnegative-integer?]{
One int64 drawn from @racket[generator] or else from @racket[(current-generator)], as
@tt{torch.empty((), dtype=torch.int64).random_(generator=g).item()}. A
@tt{DataLoader} makes this draw once per epoch before its permutation;
@racket[dataloader] makes it too, so the streams stay in step.
}

@defparam[current-generator generator (or/c generator? #f)]{
The generator a random operation draws from when its @racket[#:generator]
is @racket[#f]; @racket[#f], the default, means the target device's default
stream, which @racket[manual-seed!] seeds. A generator on another device than
the target, comparing type and index, is a contract violation blamed on the
caller, and no stream advances; under a layer constructor it is an unblamed
@racket[exn:fail:contract] naming the initializer. @Secref["streams"] lists
every random operation's stream and target.
@torch-examples[
(parameterize ([current-generator (make-generator 0)])
  (randperm 5))
(randperm 5 #:generator (make-generator 0))
]}

@defproc[(rng-state [#:device device device/c 'cpu]) tensor?]{
A copy of @racket[device]'s default generator state, @tt{torch.get_rng_state()}:
the stream @racket[manual-seed!] seeds, whatever @racket[current-generator]
holds. A uint8 CPU tensor of 5056 bytes for the CPU, 16 for CUDA and 44 for
MPS; raises @racket[exn:fail] when @racket[device] is not present.
@torch-examples[
(manual-seed! 0)
(define s (rng-state))
(define drawn (rand 3))
(set-rng-state! s)
(equal? (tensor->list drawn) (tensor->list (rand 3)))
(shape s)
]}

@defproc[(set-rng-state! [state tensor?] [#:device device device/c 'cpu])
         void?]{
Restores @racket[device]'s default generator, whatever
@racket[current-generator] holds, to a copy of @racket[state], as
@tt{torch.set_rng_state}. A @racket[state] that is not a state of the device's
type is a contract violation.}

@defproc[(generator-state [g generator?]) tensor?]{
A copy of @racket[g]'s state, @tt{g.get_state()}, in the form
@racket[rng-state] returns for @racket[g]'s device type. Reading it draws
nothing.}

@defproc[(set-generator-state! [g generator?] [state tensor?]) void?]{
@racket[g] continues from @racket[state], @tt{g.set_state(state)}, which
must be a state of @racket[g]'s device type, as for @racket[set-rng-state!].
A state read from one generator makes another replay it, and the default
stream's state may be set on a generator, and back.
@torch-examples[
(define g (make-generator 7))
(define s (generator-state g))
(define drawn (randperm 5 #:generator g))
(define h (make-generator 0))
(set-generator-state! h s)
(equal? (tensor->list drawn) (tensor->list (randperm 5 #:generator h)))
]}

@subsection[#:tag "streams"]{Which stream each draw uses}

@(define fallback
   @elem{@racket[(current-generator)], else the target's default stream})

@tabular[#:sep @hspace[2]
         #:style 'boxed
         (list (list @bold{operation} @bold{without a generator}
                     @bold{@racket[#:generator]} @bold{target})
               (list @elem{@racket[rand] @racket[randn] @racket[randint]} fallback "yes"
                     @elem{@racket[#:device], else @racket[(default-device)]})
               (list @elem{@racket[rand-like] @racket[randn-like]} fallback "yes"
                     @elem{@racket[#:device], else @racket[t]'s device})
               (list @elem{@racket[uniform!] @racket[normal!]} fallback "yes"
                     @elem{@racket[t]'s device})
               (list @racket[multinomial] fallback "yes" "the input's device")
               (list @racket[randperm] fallback "yes" "the CPU")
               (list @racket[draw-seed]
                     @elem{@racket[(current-generator)], else the CPU's default stream}
                     "yes" "none")
               (list @elem{@racket[uniform-init] @racket[kaiming-uniform]
                           @racket[normal-init] @racket[trunc-normal-init]}
                     fallback "yes" @racket[(default-device)])
               (list @elem{@racket[Linear] @racket[Conv1d] @racket[Conv2d]
                           @racket[ConvTranspose2d] @racket[Embedding] @racket[LSTM]
                           @racket[GRU] @racket[MultiheadAttention], and layers
                           built on them}
                     fallback "no" @racket[(default-device)])
               (list @elem{@racket[dropout] @racket[Dropout]}
                     @elem{@racket[(current-generator)], read once per call, else
                           libtorch's dropout on the input device's default stream;
                           a generator draws a float16 or bfloat16 mask at float32;
                           nothing is drawn at @racket[p] 0 or 1 or evaluating}
                     "yes" "the input's device")
               (list @elem{dropout inside @racket[scaled-dot-product-attention]
                           @racket[MultiheadAttention] @racket[LSTM] @racket[GRU]}
                     "the device's default stream" "no" "none")
               (list @elem{@racket[random-affine-crop] @racket[random-color-jitter]
                           @racket[random-grayscale] @racket[random-solarize]
                           @racket[crop-view] @racket[multi-crop]}
                     fallback "yes" "the batch's device")
               (list @elem{@racket[random-horizontal-flip] @racket[random-crop]}
                     @elem{@racket[(current-generator)], else the CPU's default
                           stream, drawing torchvision's per-image values}
                     "a CPU one" "none")
               (list @racket[random-resized-crop]
                     @elem{one @racket[draw-seed], then a seeded Racket generator}
                     "a CPU one" "none")
               (list @racket[dataloader]
                     @elem{seeds by @racket[draw-seed]}
                     "a CPU one" "the CPU")
               (list "loader worker"
                     @elem{@racket[(current-generator)] set to
                           @racket[(make-generator (+ s k))]}
                     "no" "none"))]
