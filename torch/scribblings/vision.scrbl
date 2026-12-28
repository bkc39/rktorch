#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels
          (for-label torch/data/loader
                     torch/vision/augment
                     torch/vision/cifar10
                     torch/vision/fashion-mnist
                     torch/vision/hymenoptera
                     torch/vision/image
                     torch/vision/image-folder
                     torch/vision/imagenet
                     torch/vision/mnist
                     torch/vision/ppm
                     torch/vision/resnet
                     torch/vision/transforms
                     torch/vision/vgg
                     torch/vision/vit
                     torch/vision/weights
                     torch/vision/diffusion))

@title{Vision datasets}

@defmodule[torch/vision/cifar10]

CIFAR-10 from its binary distribution: 60000 colour images of 32 by 32
pixels in ten classes, 50000 for training and 10000 for testing. The
archive is fetched once into the cache directory (or
@envvar{RKTORCH_CIFAR10_DIR}), checked against its published size and
SHA-256 before it is kept, and unpacked in memory; nothing else is written. Downloaded on demand, not distributed
by rktorch: check its license before use.

@racketblock[
(define loader
  (dataloader (cifar10-dataset 'train #:device (cuda-if-available))
              #:batch-size 128 #:shuffle? #t))
]

@defproc[(load-cifar10 [split (or/c 'train 'test) 'train]
                       [#:device device (or/c #f device/c) #f])
         (values tensor? tensor?)]{
The split's images as a float32 tensor of shape @tt{[N 3 32 32]} with
pixels in @tt{[-1, 1]}, and its labels as an int64 tensor of shape
@tt{[N]}, the layout a diffusion model trains on, built on
@racket[device] or else the default device. The five training batches
come back as one tensor.
}

@defproc[(cifar10-dataset [split (or/c 'train 'test) 'train]
                          [#:device device (or/c #f device/c) #f])
         dataset?]{
@racket[load-cifar10] as a @racket[tensor-dataset], so a loader over it
batches where the tensors live.
}

@defthing[cifar10-label-names (listof string?)]{
The ten class names in label order, @racket["airplane"] through
@racket["truck"], as the archive's @tt{batches.meta.txt} lists them.
}

@defproc[(load-cifar10-fixture) (values tensor? tensor?)]{
256 synthetic images and their labels, in the same form as
@racket[load-cifar10]: each class is a colour and a stripe direction. For
tests and offline examples.
}

@defproc[(cifar10-records->tensors [bs bytes?]
                                   [#:device device (or/c #f device/c) #f])
         (values tensor? tensor?)]{
Parses a buffer of 3073-byte records, one label byte followed by the
red, green and blue planes of an image, into the tensors above, on
@racket[device] or else the default device. A buffer that is not a whole
number of records is an error.
}

@defproc[(cifar10-archive-files) (listof (cons/c string? bytes?))]{
Every file of the cached archive by base name, unpacked in memory,
fetching the archive first when the cache lacks it.
}

@defproc[(cifar10-cached?) boolean?]{
Whether the archive is already in the cache, so a caller can decide
whether to trigger the fetch; the tests only touch a cached archive.
}

@defproc[(tar-entries [bs bytes?]) (listof (cons/c string? bytes?))]{
The regular files of an uncompressed tar buffer, name and contents,
enough for the archives the datasets ship in.
}

@section{MNIST}

@defmodule[torch/vision/mnist]

The handwritten digits, fetched once from the mirror torchvision uses into
the cache directory, checked against their published sizes and SHA-256s before
they are kept, and decoded from the IDX files. Downloaded on demand,
not distributed by rktorch: check its license before use.

@defproc[(load-mnist [split (or/c 'train 'test) 'train]) (values tensor? tensor?)]{
The split's images as a float32 tensor of shape @tt{[N 1 28 28]} with
pixels in @tt{[0, 1]}, and its labels as an int64 tensor of shape
@tt{[N]}: 60000 training digits or 10000 test ones.}

@defproc[(load-mnist-fixture) (values tensor? tensor?)]{
256 synthetic digits and their labels, in the same form as
@racket[load-mnist]: each digit is a 5 by 7 bitmap glyph. What the tests
and the offline examples train on.}

@section{Fashion-MNIST}

@defmodule[torch/vision/fashion-mnist]

Zalando's Fashion-MNIST, torchvision's @tt{FashionMNIST}: 28 by 28 grey images of
clothing in ten classes, in MNIST's IDX layout, 60000 for training and 10000 for
testing. Fetched once from torchvision's mirror into the cache directory (or
@envvar{RKTORCH_FASHION_MNIST_DIR}); a download whose MD5 is not torchvision's is not
cached, and loading a cached file whose MD5 is not torchvision's is an error naming it.
MIT-licensed; a real subset ships as the fixture.

@defproc[(load-fashion-mnist [split (or/c 'train 'test) 'train]
                             [#:device device (or/c #f device/c) #f])
         (values tensor? tensor?)]{
As @racket[load-mnist]: float32 images @tt{[N 1 28 28]} in @tt{[0, 1]} and int64
labels @tt{[N]}, decoded on the CPU as @tt{ToTensor} does and moved to
@racket[device] or else the default device.}

@defproc[(fashion-mnist-dataset [split (or/c 'train 'test) 'train]
                                [#:device device (or/c #f device/c) #f]) dataset?]{
@racket[load-fashion-mnist] as a @racket[tensor-dataset].}

@defthing[fashion-mnist-classes (listof string?)]{
The class names in label order, @tt{FashionMNIST.classes}.}

@defproc[(load-fashion-mnist-fixture [split (or/c 'train 'test) 'train]
                                     [#:device device (or/c #f device/c) #f])
         (values tensor? tensor?)]{
The first 512 training or 128 test records of the real dataset, committed with
Zalando's MIT notice, in the form of @racket[load-fashion-mnist]. What the parity
tests train on.}

@defproc[(fashion-mnist-cached?) boolean?]{
Whether all four files are present in the cache, as torchvision's @tt{_check_exists};
their MD5 is checked when they are loaded.}

@torch-examples[
(require torch/vision/fashion-mnist)
(define-values (xs ys) (load-fashion-mnist-fixture 'test))
(shape xs)
(list-ref fashion-mnist-classes (ref ys 0))
]

@section{Diffusion}

@defmodule[torch/vision/diffusion]

The pieces of a denoising diffusion model in the epsilon-prediction form:
a schedule of noise levels, the closed-form jump to any timestep, and a
small UNet. The training loop and the sampler are the examples' business.

@defproc[(linear-schedule [steps exact-positive-integer? 1000]
                          [#:beta-start beta-start (real-in 0 1) 1e-4]
                          [#:beta-end beta-end (real-in 0 1) 0.02])
         schedule?]{
The DDPM schedule: @racket[steps] variances evenly spaced from
@racket[beta-start] to @racket[beta-end], with their alphas and cumulative
products as float32 tensors on the default device, so build it where the
model lives.
}

@defproc[(cosine-schedule [steps exact-positive-integer? 1000]
                          [#:offset offset finite-nonnegative-real? 0.008])
         schedule?]{
The improved-DDPM schedule: cumulative products following a squared cosine
of the timestep, each variance capped at @racket[0.999].
}

@deftogether[(@defproc[(schedule? [v any/c]) boolean?]
              @defproc[(schedule-steps [s schedule?]) exact-positive-integer?]
              @defproc[(schedule-betas [s schedule?]) tensor?]
              @defproc[(schedule-alphas [s schedule?]) tensor?]
              @defproc[(schedule-alpha-bars [s schedule?]) tensor?])]{
A schedule and its tables, each of shape @tt{[steps]}.
}

@defproc[(q-sample [s schedule?] [x0 tensor?] [t int64-vector?] [noise tensor?])
         tensor?]{
@tt{q(x_t | x_0)} in closed form: with @tt{a} the cumulative product at each
image's timestep @racket[t], an int64 tensor of shape @tt{[N]},
@tt{sqrt(a) x0 + sqrt(1 - a) noise}. @racket[noise] is drawn by the caller,
typically @racket[randn-like], so a seeded run replays.
}

@defproc[(sinusoidal-embedding [t int64-vector?] [dim even-positive-integer?])
         tensor?]{
Timesteps @racket[t], shape @tt{[N]}, as @tt{[N dim]} sinusoidal features:
the sine half then the cosine half over frequencies falling geometrically
from @tt{1} to @tt{1/10000}. It is @racket[sinusoidal-positions] with
@racket[#:layout 'halves], the timesteps as the positions, under a name
and a contract that ask for int64 timesteps.
}

@defproc[(TimeEmbedding [dim even-positive-integer?]) time-embedding?]{
A layer mapping timesteps to a @tt{[N 4dim]} embedding: the sinusoidal
features through two @racket[Linear] layers with a silu between.
}

@defproc[(ResBlock [in channels/c] [out channels/c]
                   [t-dim exact-positive-integer?]
                   [#:dropout dropout (real-in 0 1) 0])
         res-block?]{
The UNet's block: @racket[GroupNorm] of 32 groups, silu, a 3x3
@racket[Conv2d], the time embedding projected and added per channel, a
second norm, silu, @racket[Dropout] and convolution, plus the residual
through a 1x1 convolution when the widths differ. Widths are multiples of
32, the group count.
}

@defproc[(AttentionBlock [channels channels/c]) attention-block?]{
Single-head self-attention over a feature map, the DDPM form: after a
norm each pixel's channels are one token, @racket[Linear] maps give the
queries, keys and values, softmax over the dot products scaled by
@tt{1/sqrt(channels)} mixes the tokens, a @racket[Linear] projection
follows, and the result is added to the input. The convolutional path
before the block is the encoder that turns pixels into these tokens. The
attention itself is one call to @racket[scaled-dot-product-attention]
over all @tt{H·W} tokens of each image, with no mask, so libtorch can run
a fused kernel rather than hold the @tt{[H·W, H·W]} weights.
}

@defproc[(Downsample [channels channels/c]) downsample?]{
A stride-2 3x3 convolution; called as @racket[(down x temb)] so it slots
into the down path beside the blocks, the embedding ignored.
}

@defproc[(Upsample [channels channels/c]) upsample?]{
Nearest-neighbour doubling through @racket[upsample-nearest2d] followed
by a 3x3 convolution, the DDPM upsampling that avoids the checkerboard of
a transposed convolution.
}

@defproc[(UNet [#:base base channels/c 128]
               [#:mults mults (listof exact-positive-integer?) '(1 2 2 2)]
               [#:blocks blocks exact-positive-integer? 2]
               [#:attention attention (listof exact-positive-integer?) '(16)]
               [#:dropout dropout (real-in 0 1) 0.1]
               [#:classes classes (or/c #f exact-positive-integer?) #f])
         unet?]{
The DDPM UNet for 32x32 RGB images, the paper's CIFAR-10 configuration
by default: one resolution level per entry of @racket[mults], at most
five of them from 32x32 down to 2x2, each @racket[base] times that entry
wide and half the resolution of the last,
@racket[blocks] @racket[ResBlock]s per level on the way down and one more
per level on the way up, each followed by an @racket[AttentionBlock] at
the resolutions listed in @racket[attention], each of which must be one
of the levels' resolutions, a @racket[Downsample]
between levels going down and an @racket[Upsample] coming up, a middle
of block, attention, block, and a @racket[TimeEmbedding] of @racket[base]
features. Every block's output on the way down is concatenated back in on
the way up. With @racket[classes] the network is class-conditional: an
@racket[Embedding] of that many labels plus one null label, added to the
time embedding, so a label of @racket[classes] means "no label" for
classifier-free guidance. Called as @racket[(net x _t y)] it returns the
noise estimate for @racket[x] at timesteps @racket[_t] and int64 labels
@racket[y], which is @racket[#f] for an unconditional network. The
default network has 35.7 million parameters.
}

@defproc[(unet-classes [net unet?]) (or/c #f exact-positive-integer?)]{
The class count @racket[net] was built with, also its null label, or
@racket[#f] for an unconditional network.
}

@deftogether[(@defproc[(time-embedding? [v any/c]) boolean?]
              @defproc[(res-block? [v any/c]) boolean?]
              @defproc[(attention-block? [v any/c]) boolean?]
              @defproc[(downsample? [v any/c]) boolean?]
              @defproc[(upsample? [v any/c]) boolean?]
              @defproc[(unet? [v any/c]) boolean?])]{
The predicates of the layers above.
}

@section{Transforms}

@defmodule[torch/vision/transforms]

The preprocessing a pretrained network expects, and augmentation on an
image batch where it lives. Every transform returns a tensor on its
input's device.

@torch-examples[
(require torch/vision/image torch/vision/transforms)
(define photo
  (read-image (collection-file-path "smooth-401x299.jpg"
                                    "torch" "vision" "fixtures" "images")))
(shape photo)
(define x
  (imagenet-normalize
   (center-crop (resize (convert-image-dtype photo) 256) 224)))
(shape x)
(item (max (abs (- x (imagenet-preprocess photo)))))
]

The first four are torchvision's @tt{transforms.functional} of the same
names, @racket[resize] its @tt{transforms.v2.functional} one, and take an
image, @tt{[C H W]}, or a batch, @tt{[N C H W]}, as does
@racket[imagenet-preprocess].

@defproc[(convert-image-dtype [x tensor?]
                              [target-dtype (or/c 'uint8 'float16 'bfloat16
                                                  'float32 'float64)
                                            'float32])
         tensor?]{
@racket[x] as @racket[target-dtype], rescaled between the two conventions for
pixels: a @racket['uint8] image holds 0 to 255, a float one 0 to 1. So a
decoded image divides by 255 on the way to a float dtype, and a float
image multiplies by @racket[255.999] and truncates on the way back, which
lands 1.0 on 255 and nothing past it. Between two float dtypes it is
@racket[to-dtype]; to its own dtype it is @racket[x] itself.
}

@defproc[(resize [x tensor?]
                 [size (or/c exact-positive-integer?
                             (list/c exact-positive-integer?
                                     exact-positive-integer?))]
                 [#:antialias? antialias? boolean? #t])
         tensor?]{
torchvision v2's @tt{F.resize}: resamples the image or batch @racket[x],
@racket['uint8] or float, to @racket[size] bilinearly, keeping its dtype. A
pair is the new height and width; a single number is the new length of the
shorter side, the longer one scaled to keep the aspect ratio and truncated,
so @tt{[3 299 401]} resized to 256 is @tt{[3 256 343]}. At its own size
@racket[x] comes back as it is. With @racket[antialias?], the default, a
downscale widens the triangle filter to the scale factor as Pillow does
(@tt{_upsample_bilinear2d_aa}); without it each output interpolates the two
inputs nearest its centre (@tt{upsample_bilinear2d}).

A @racket['uint8] image takes torchvision's path on the same host: on a CPU
whose @racket[(cpu-capability)] is @racket['avx2] or @racket['avx512], or an
arm64 CPU, ATen's kernel resamples the bytes in fixed point; anywhere else it
is resampled in float32, rounded half to even and narrowed back. The result
equals torchvision's byte for byte, and the two paths differ by at most one
count. The half dtypes are resampled in float32. A float result is
differentiable. Other dtypes are a contract violation.

@torch-examples[
(define photo
  (read-image (collection-file-path "smooth-401x299.jpg"
                                    "torch" "vision" "fixtures" "images")))
(dtype (resize photo 256))
(shape (resize photo 256))
(eq? (resize photo '(299 401)) photo)
]}

@defproc[(center-crop [x tensor?]
                      [size (or/c exact-positive-integer?
                                  (list/c exact-positive-integer?
                                          exact-positive-integer?))])
         tensor?]{
The central @racket[size] window of @racket[x], of any dtype, a view on
its storage. A pair is the height and width, a single number a square.
The window's offset is half the difference rounded to even, as Python's
@tt{round} does in torchvision. A window larger than the image is a
contract violation, where torchvision would pad.
}

@defproc[(normalize [x tensor?]
                    [mean (listof real?)]
                    [std (listof real?)]
                    [#:inplace? inplace? boolean? #f])
         tensor?]{
torchvision's @tt{F.normalize} of the float image or batch @racket[x]:
subtracts @racket[mean] and divides by @racket[std], each one value per
channel or one for all, with no zero in @racket[std]; with
@racket[inplace?] the result is @racket[x], overwritten.

@torch-examples[
(define pixel (tensor '(((0.5)) ((0.5)) ((0.5)))))
(tensor->list (normalize pixel '(0.5) '(0.25)))
(tensor->list (normalize pixel imagenet-mean imagenet-std))
]}

@deftogether[(@defthing[imagenet-mean (listof real?)]
              @defthing[imagenet-std (listof real?)])]{
The per-channel statistics the torchvision ImageNet weights were trained
with, @racket['(0.485 0.456 0.406)] and @racket['(0.229 0.224 0.225)].
}

@defproc[(imagenet-preprocess [x tensor?]) tensor?]{
The whole input pipeline of torchvision's ImageNet classifiers for the
three-channel image or batch @racket[x], @racket['uint8] or float:
@racket[convert-image-dtype] to @racket['float32], @racket[resize] with
the shorter side to 256, @racket[center-crop] to 224 and
@racket[imagenet-normalize]. It resizes the float image, where
torchvision's @tt{ImageClassification} resizes a @racket['uint8] tensor
and rounds it back to bytes first, so the two differ by that rounding.
}

@defproc[(imagenet-normalize [x tensor?]) tensor?]{
@racket[(normalize x imagenet-mean imagenet-std)] for a three-channel
float image or batch in @tt{[0, 1]}, the input every pretrained
torchvision classifier expects after @racket[resize] to 256 and
@racket[center-crop] to 224.
}

The random transforms take an image, @tt{[C H W]}, or a batch,
@tt{[N C H W]}, and return one of the same rank; an image is a batch of
one. @racket[random-horizontal-flip] and @racket[random-crop] draw from the
torch generator as torchvision's do, so the same seed picks the same flips
and windows. @racket[random-resized-crop] draws per image on the host from
a Racket generator that one @racket[draw-seed] from the torch generator
seeds per batch, so a loader built on @racket[(make-generator 0)] replays
its crops as well as its batch order, but a torchvision pipeline on the
same seed picks different ones.

@racketblock[
(define g (make-generator 0))
(define loader
  (dataloader (cifar10-dataset 'train #:device (cuda-if-available))
              #:batch-size 128 #:shuffle? #t #:generator g))
(for ([(xb yb) (in-dataloader loader)])
  (define augmented
    (random-horizontal-flip (random-crop xb #:padding 4 #:generator g)
                            #:generator g))
  ...)
]

@defproc[(random-horizontal-flip [x tensor?]
                                 [#:p p (real-in 0 1) 0.5]
                                 [#:generator generator (or/c generator? #f) #f])
         tensor?]{
Mirrors the image @racket[x], or each image of the batch @racket[x], along
its width with probability @racket[p]; the rest pass through unchanged. Each image draws
one @tt{torch.rand} from @racket[generator] and flips when it is below
@racket[p] as a float32, as torchvision's @tt{RandomHorizontalFlip} does
for one image. The answer is @racket[x] itself when no image flips, and
one @racket[flip] of it when all do.
With @racket[generator] @racket[#f], the draws come from
@racket[(current-generator)]; either way the generator lives on the CPU.
}

@defproc[(random-resized-crop [x tensor?]
                              [size exact-positive-integer?]
                              [#:scale scale (list/c (and/c (real-in 0 1) positive?)
                                                     (and/c (real-in 0 1) positive?))
                                       '(0.08 1.0)]
                              [#:ratio ratio (list/c (and/c real? positive?)
                                                     (and/c real? positive?))
                                       '(3/4 4/3)]
                              [#:antialias? antialias? boolean? #t]
                              [#:generator generator (or/c generator? #f) #f])
         tensor?]{
torchvision's @tt{RandomResizedCrop}, the ImageNet training augmentation:
a window covering a random share of the image's area, drawn from
@racket[scale], at an aspect ratio drawn log-uniformly from
@racket[ratio], cut at a random position and resized to
@racket[size] by @racket[size]. Ten draws that do not fit fall back to
the central window at the nearest admissible ratio, as torchvision does.
Both pairs are ascending.
With @racket[generator] @racket[#f], the batch seed comes from
@racket[(current-generator)]; either way the generator lives on the CPU.

@racket[x] is a @racket['uint8] or float image, or a batch whose images each
get their own window; the window is a view, and only it is resampled, by
@racket[resize] with @racket[antialias?]. So a training pipeline crops the
decoded bytes and converts only the crop, as torchvision's does:

@torch-examples[
(~> photo
    (random-resized-crop 224 #:generator (make-generator 0))
    convert-image-dtype
    (normalize imagenet-mean imagenet-std)
    shape)
]}

@defproc[(random-crop [x (and/c tensor?
                               (λ (x)
                                 (match (tensor-shape x)
                                   [(or (list _ h w) (list _ _ h w))
                                    (and (positive? h) (positive? w))]
                                   [_ #f])))]
                      [#:padding padding exact-nonnegative-integer? 4]
                      [#:generator generator (or/c generator? #f) #f])
         tensor?]{
Pads the image @racket[x], or every image of the batch @racket[x], whose
height and width are positive, with @racket[padding] zero pixels on each side and cuts a
window of the original size at a per-image offset, torchvision's
@tt{RandomCrop(32, padding=4)} for CIFAR-10. Each image draws its top,
then its left offset as @tt{torch.randint(0, 2 * padding + 1)} does from
@racket[generator]. An image or a batch of one is padded once and answered
as a view of the window; a larger batch is cut in a number of native calls independent
of its size. With @racket[padding] 0 it answers @racket[x] and draws
nothing.
With @racket[generator] @racket[#f], the draws come from
@racket[(current-generator)]; either way the generator lives on the CPU.
}

@section{ResNet}

@defmodule[torch/vision/resnet]

The residual network for 32x32 images: a 3x3 stem in place of ImageNet's
7x7 stem and max-pool, four stages of basic blocks doubling the width and
halving the resolution, global average pooling and a linear head. Every
convolution is bias-free, as its batch norm absorbs the bias. The training
loop is @filepath{torch/scribblings/examples/09-resnet.rkt}.

@defproc[(BasicBlock [in exact-positive-integer?]
                     [out exact-positive-integer?]
                     [#:stride stride exact-positive-integer? 1])
         basic-block?]{
Two 3x3 convolutions with batch norm and a ReLU between, added to the
input and passed through a ReLU; when the stride or the width changes, a
1x1 convolution with batch norm projects the input first, and otherwise the
shortcut is the identity with no parameters of its own, as torchvision.
}

@defproc[(ResNet [#:classes classes exact-positive-integer? 10]
                 [#:base base exact-positive-integer? 64]
                 [#:blocks blocks (list/c exact-positive-integer?
                                          exact-positive-integer?
                                          exact-positive-integer?
                                          exact-positive-integer?)
                                   '(2 2 2 2)])
         resnet?]{
The stem at @racket[base] channels, then four stages of @racket[blocks]
basic blocks at @racket[base], twice, four and eight times that, the last
three at stride 2, and the head. The default is ResNet-18 as the CIFAR-10
literature shapes it, 11.2 million parameters; @racket[(ResNet #:base 16)]
is the narrow one the tests and the parity twin train. Called on an
@tt{[N 3 32 32]} batch it returns @tt{[N classes]} logits; any other rank
or channel count is a contract violation, blamed on the caller.
}

@deftogether[(@defproc[(basic-block? [v any/c]) boolean?]
              @defproc[(resnet? [v any/c]) boolean?])]{
The predicates.
}

@subsection{The ImageNet networks}

The residual networks of He, Zhang, Ren and Sun at ImageNet's scale, in
torchvision's layout and under its field names, so its pretrained weights
load into them: a 7x7 stride-2 stem, batch norm and a 3x3 stride-2
max-pool, four stages at 64, 128, 256 and 512 channels, the last three
starting at stride 2, global average pooling and a linear head. Called
on an @tt{[N 3 H W]} batch, typically 224 by 224 after
@racket[imagenet-preprocess], they return @tt{[N classes]} logits; put
them in @racket['eval] mode first when classifying, so their batch norms
use the saved running statistics.

@racketblock[
(define net (resnet18 #:pretrained? #t))
(in-eval-mode net
  (with-no-grad (net (unsqueeze (imagenet-preprocess image) 0))))
]

@deftogether[(@defproc[(resnet18 [#:pretrained? pretrained? boolean? #f]
                                 [#:classes classes exact-positive-integer? 1000])
                       imagenet-resnet?]
              @defproc[(resnet34 [#:pretrained? pretrained? boolean? #f]
                                 [#:classes classes exact-positive-integer? 1000])
                       imagenet-resnet?]
              @defproc[(resnet50 [#:pretrained? pretrained? boolean? #f]
                                 [#:classes classes exact-positive-integer? 1000])
                       imagenet-resnet?])]{
ResNet-18 and ResNet-34, with two and three to six @racket[BasicBlock]s
per stage, and ResNet-50, with @racket[Bottleneck]s: 11.7, 21.8 and 25.6
million parameters. With @racket[pretrained?], torchvision's
@tt{IMAGENET1K_V1} weights are fetched through
@racket[pretrained-weights] and loaded with @racket[torchvision-key] as
the rename; their top-1 accuracies on ImageNet's validation set are
69.8, 73.3 and 76.1 percent. With a @racket[classes] other than 1000 the
backbone is still loaded but the head is a fresh @racket[Linear] of that
width, what assigning a new @tt{model.fc} does in PyTorch: the start of
fine-tuning on a new task.
}

@defproc[(ImageNetResNet [blocks (list/c exact-positive-integer?
                                         exact-positive-integer?
                                         exact-positive-integer?
                                         exact-positive-integer?)]
                         [#:block block (or/c 'basic 'bottleneck) 'basic]
                         [#:classes classes exact-positive-integer? 1000])
         imagenet-resnet?]{
The network the three builders make, with @racket[blocks] blocks of the
given kind per stage, for the other depths: @racket['(3 4 23 3)] with
bottlenecks is ResNet-101. Its fields are @racket[conv1], @racket[bn1],
@racket[maxpool], @racket[layer1] through @racket[layer4] and
@racket[fc].
}

@defproc[(Bottleneck [in exact-positive-integer?]
                     [width exact-positive-integer?]
                     [#:stride stride exact-positive-integer? 1])
         bottleneck?]{
A 1x1 convolution down to @racket[width] channels, a 3x3 at
@racket[stride], and a 1x1 out to four times @racket[width], each with
batch norm and all but the last followed by a ReLU, added to the input
and passed through a ReLU. Where the stride or the width changes, the
shortcut projects the input as @racket[BasicBlock]'s does. The stride
sits on the 3x3 convolution, torchvision's version 1.5 of the block.
}

@deftogether[(@defproc[(imagenet-resnet? [v any/c]) boolean?]
              @defproc[(bottleneck? [v any/c]) boolean?])]{
The predicates.
}

@defproc[(torchvision-key [key string?]) string?]{
A torchvision checkpoint key as the network in this module names it: its
@tt{downsample} is @racket[shortcut] here, and every underscore becomes a
hyphen, so @tt{layer2.0.downsample.1.running_mean} is
@tt{layer2.0.shortcut.1.running-mean}. The @racket[#:rename] the
builders pass to @racket[load-state!].
}

@subsection{ImageNet classes}

@defmodule[torch/vision/imagenet]

@defthing[imagenet-classes (listof string?)]{
The thousand ImageNet class names in label order, as torchvision's
weights list them, so the index of a logit names its class:
@racket[(list-ref imagenet-classes 309)] is @racket["bee"] and 310
@racket["ant"]. The names are unique; where ImageNet has two classes
called @tt{crane}, torchvision names the bird @tt{crane bird}.
}

@section{VGG}

@defmodule[torch/vision/vgg]

The convolutional half of VGG-16 (Simonyan and Zisserman, @italic{Very
Deep Convolutional Networks for Large-Scale Image Recognition}, ICLR 2015),
torchvision's @tt{vgg16().features}: thirteen 3-by-3 convolutions, each
followed by a ReLU, in five stages that each end in a 2-by-2 max-pool. It
is what style transfer and perceptual losses read activations from; the
classifier that follows it in the full network is left out.

@defproc[(vgg16-features [#:pretrained? pretrained? boolean? #f])
         vgg16-features?]{
The features as a layer with one child, @racket[features], a
@racket[Sequential] of 31 steps in torchvision's slots, so its parameters
are named @tt{features.0.weight}, @tt{features.2.weight} and on up to
@tt{features.28.bias}, as torchvision names them, and a step's index is
torchvision's. Walking @racket[(child-ref net "features")] with
@racket[in-layers] gives each step's output in turn. It takes an RGB batch
and returns 512 channels at a thirty-second of the input's height and
width.

With @racket[#:pretrained? #t] it loads torchvision's @tt{IMAGENET1K_V1}
weights, the @racket['vgg16-features-imagenet1k-v1] checkpoint of
@racket[pretrained-weights], which has exactly these names. The network
was trained on images normalised by @racket[imagenet-normalize].

@torch-examples[
(require torch/vision/vgg)
(define net (vgg16-features))
(shape (net (zeros 1 3 64 64)))
]}

@defproc[(vgg16-features? [v any/c]) boolean?]{
Whether @racket[v] is a layer @racket[vgg16-features] built.
}

@section{Vision Transformer}

@defmodule[torch/vision/vit]

The Vision Transformer of Dosovitskiy et al. (@italic{An Image is Worth
16x16 Words}, ICLR 2021) in its pre-norm form: the image cut into square
patches, each projected to a token, a learned class token in front, learned
positions added, a stack of @racket[TransformerEncoderLayer]s and a final
@racket[LayerNorm]. Its parameters carry timm's names with an underscore
spelled as a hyphen (@racket["cls-token"], @racket["pos-embed"],
@racket["patch-embed.proj"], @racket["blocks"], @racket["norm"],
@racket["head"]); inside a block they are
@racket[TransformerEncoderLayer]'s, the attention's three input projections
@racket["query"], @racket["key"] and @racket["value"], as Hugging Face's.

@defproc[(VisionTransformer
          [#:image-size image-size
                        (or/c exact-positive-integer?
                              (list/c exact-positive-integer?
                                      exact-positive-integer?))
                        224]
          [#:patch patch exact-positive-integer? 16]
          [#:in-channels in-channels exact-positive-integer? 3]
          [#:width width exact-positive-integer? 768]
          [#:depth depth exact-positive-integer? 12]
          [#:heads heads exact-positive-integer? 12]
          [#:ffn-width ffn-width exact-positive-integer? (* 4 width)]
          [#:dropout dropout (and/c real? (>=/c 0) (</c 1)) 0.0]
          [#:layer-norm-eps layer-norm-eps (and/c real? positive?) 1e-6]
          [#:classes classes (or/c #f exact-positive-integer?) #f])
         vision-transformer?]{
A ViT for images of @racket[image-size] pixels, a side or a height and a
width, each a multiple of @racket[patch]; the default is ViT-B/16 without
a head. @racket[depth] blocks of @racket[heads] heads, each with a GELU
feed-forward @racket[ffn-width] wide; @racket[heads] divides
@racket[width]. With @racket[classes], a @racket[Linear] head reads the
class token. Every @racket[Linear] starts from @racket[trunc-normal-init]
at a standard deviation of 0.02 with zero biases, and so do the class token
and the positions; the patch projection keeps @racket[Conv2d]'s.

@racket[dropout] is each block's @racket[TransformerEncoderLayer]
dropout: on the attention probabilities, after the attention, inside and
after the feed-forward; none follows the position add. That differs from
timm's @tt{drop_rate} and torchvision's @tt{dropout}, which drop after the
position add and leave the attention probabilities to a separate rate.

Applied as @racket[(vit x #:output output)] to a floating-point
@tt{[N in-channels H W]} batch whose sides are multiples of
@racket[patch], it answers by @racket[output]:

@tabular[#:sep @hspace[2]
         #:style 'boxed
         (list (list @bold{@racket[output]} @bold{result})
               (list @racket['head]
                     @elem{the head's @tt{[N classes]}, or the class
                           token's @tt{[N width]} without a head})
               (list @racket['cls] @elem{the normalised class token,
                                         @tt{[N width]}})
               (list @racket['tokens] @elem{every normalised token,
                                            @tt{[N 1+T width]}})
               (list @racket['attention]
                     @elem{the last block's attention weights per head,
                           @tt{[N heads 1+T 1+T]}}))]

An image of another size than @racket[image-size] gets the patch positions
resized bicubically to its grid, the class token's position kept, as
DINO and Hugging Face's @tt{interpolate_pos_encoding} do.

@torch-examples[
(require torch/vision/vit)
(define vit (VisionTransformer #:image-size 32 #:patch 4 #:width 192
                               #:depth 2 #:heads 3 #:classes 10))
(shape (vit (randn 2 3 32 32)))
(shape (vit (randn 2 3 16 16) #:output 'tokens))
]}

@defproc[(PatchEmbed [in-channels exact-positive-integer?]
                     [width exact-positive-integer?]
                     [patch exact-positive-integer?])
         patch-embed?]{
The patch projection, a @racket[Conv2d] from @racket[in-channels] to
@racket[width] with a @racket[patch]-wide kernel and stride, child
@racket["proj"]. Applied to a floating-point @tt{[N in-channels H W]}
batch whose sides are multiples of @racket[patch], it answers the
@tt{[N T width]} tokens, row by row.
}

@deftogether[(@defproc[(vision-transformer? [v any/c]) boolean?]
              @defproc[(patch-embed? [v any/c]) boolean?])]{
The predicates.
}

@defproc[(huggingface-vit-key [key string?]) (or/c string? #f)]{
A Hugging Face @tt{ViTModel} or @tt{ViTForImageClassification} key as
@racket[VisionTransformer] names it, for @racket[load-state!]'s
@racket[#:rename]; their layer norms use an epsilon of @racket[1e-12]. The
pooler is dropped, and a key it does not know comes back unchanged, so
@racket[load-state!] reports it.

@torch-examples[
(require torch/vision/vit)
(huggingface-vit-key "vit.encoder.layer.0.attention.attention.query.weight")
(huggingface-vit-key "pooler.dense.bias")
]}

@section{Augmentation on the device}

@defmodule[torch/vision/augment]

Augmentations of a whole image batch where it lives, in a number of native
calls independent of the batch size, for a trainer's
@tt{on-after-batch-transfer}. Each image gets its own parameters, drawn
on the batch's device from @racket[#:generator], else from
@racket[(current-generator)], else from the device's default stream; a
generator on another device is the caller's error. A tensor argument is
checked for its shape, dtype and device only, never read on the host.
Images are @tt{[N C H W]} with values in @racket[0] to @racket[1].

@defproc[(resized-crop [x tensor?]
                       [boxes tensor?]
                       [size (or/c exact-positive-integer?
                                   (list/c exact-positive-integer?
                                           exact-positive-integer?))]
                       [#:flip flip (or/c #f tensor?) #f]
                       [#:padding-mode padding-mode
                                       (or/c 'zeros 'border 'reflection)
                                       'reflection])
         tensor?]{
Cuts each image's box from the float batch @racket[x] and resamples it
bilinearly to @racket[size], a side or a height and a width: one
@racket[affine-grid] and one @racket[grid-sample]. @racket[boxes] is
@tt{[N 4]}, a float row @tt{(top left height width)} in pixels per image,
on @racket[x]'s device; a box need not fall on pixel edges, nor inside the
image, whose outside @racket[padding-mode] supplies. @racket[flip], a bool
@tt{[N]}, mirrors the images it marks.

torchvision's @tt{resized_crop} with @tt{antialias=False} gives the same
pixels on a downscale; on an upscale, the rows and columns at a box's edge
read the neighbouring image pixels where torchvision repeats the box's own.

@torch-examples[
(require torch/vision/augment)
(define x (rand 2 3 32 32))
(shape (resized-crop x (tensor '((4.0 4.0 24.0 24.0) (0.0 8.0 32.0 16.0))) 16))
]}

@deftogether[(@defproc[(adjust-brightness [x tensor?]
                                           [factor (or/c (and/c real? (>=/c 0)) tensor?)])
                       tensor?]
              @defproc[(adjust-contrast [x tensor?]
                                         [factor (or/c (and/c real? (>=/c 0)) tensor?)])
                       tensor?]
              @defproc[(adjust-saturation [x tensor?]
                                           [factor (or/c (and/c real? (>=/c 0)) tensor?)])
                       tensor?]
              @defproc[(adjust-hue [x tensor?]
                                   [factor (or/c (real-in -0.5 0.5) tensor?)])
                       tensor?])]{
torchvision v2's @tt{transforms.v2.functional} of the same names on a float
batch, three channels except for brightness. @racket[factor] is one real
for every image or a float @tt{[N]} on @racket[x]'s device, one per image.
A factor of 1 (0 for the hue) leaves the image as it is; the hue turns by
@racket[factor] of a full turn, so a factor tensor's entries may lie
outside @racket[-0.5] to @racket[0.5].
}

@defproc[(rgb->grayscale [x tensor?] [#:channels channels (or/c 1 3) 1])
         tensor?]{
The luma @racket[(+ (* 0.2989 r) (* 0.587 g) (* 0.114 b))] of each pixel of
a three-channel float batch, in one channel or repeated in three,
torchvision's @tt{rgb_to_grayscale}.
}

@defproc[(solarize [x tensor?] [threshold (or/c real? tensor?)]) tensor?]{
Pixels at or above @racket[threshold], one real or a float @tt{[N]} per
image, become @racket[(- 1 x)].
}

@defproc[(random-affine-crop [x tensor?]
                             [size (or/c exact-positive-integer?
                                         (list/c exact-positive-integer?
                                                 exact-positive-integer?))]
                             [#:scale scale (list/c (and/c (real-in 0 1) positive?)
                                                    (and/c (real-in 0 1) positive?))
                                      '(0.08 1.0)]
                             [#:ratio ratio (list/c (and/c real? positive?)
                                                    (and/c real? positive?))
                                      '(3/4 4/3)]
                             [#:flip-p flip-p (real-in 0 1) 0.0]
                             [#:padding-mode padding-mode
                                             (or/c 'zeros 'border 'reflection)
                                             'reflection]
                             [#:generator generator (or/c generator? #f) #f])
         tensor?]{
A random resized crop of each image of the float batch @racket[x] to
@racket[size]: a window covering a share of the area drawn from
@racket[scale], at an aspect ratio drawn log-uniformly from
@racket[ratio], each side clipped to the image's, at a uniform position,
mirrored with probability @racket[flip-p]. Both pairs are ascending.
Unlike @racket[random-resized-crop] there are no ten retries, no
antialias, and the window does not snap to pixels. Draws four
@racket[rand]s of @tt{N}, and a fifth for the flip when @racket[flip-p] is
positive.
}

@defproc[(random-color-jitter [x tensor?]
                              [#:brightness brightness (and/c real? (>=/c 0)) 0]
                              [#:contrast contrast (and/c real? (>=/c 0)) 0]
                              [#:saturation saturation (and/c real? (>=/c 0)) 0]
                              [#:hue hue (real-in 0 0.5) 0]
                              [#:p p (real-in 0 1) 1.0]
                              [#:generator generator (or/c generator? #f) #f])
         tensor?]{
torchvision's @tt{RandomApply([ColorJitter(brightness, contrast,
saturation, hue)], p)} per image of a three-channel float batch, always in
the order brightness, contrast, saturation, hue: a factor drawn uniformly
from @racket[(list (max 0 (- 1 s)) (+ 1 s))] for a strength @racket[s], the hue
from @racket[(list (- hue) hue)]. Images not selected go through with
neutral factors. Draws five @racket[rand]s of @tt{N}, none when @racket[p]
is 0, which returns @racket[x].
}

@defproc[(random-grayscale [x tensor?]
                           [#:p p (real-in 0 1) 0.1]
                           [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@racket[rgb->grayscale] in three channels with probability @racket[p] per
image. Draws one @racket[rand] of @tt{N}, none when @racket[p] is 0.
}

@defproc[(random-solarize [x tensor?]
                          [threshold real?]
                          [#:p p (real-in 0 1) 0.5]
                          [#:generator generator (or/c generator? #f) #f])
         tensor?]{
@racket[solarize] at @racket[threshold] with probability @racket[p] per
image. Draws one @racket[rand] of @tt{N}, none when @racket[p] is 0.
}

@defproc[(crop-view [#:size size (or/c exact-positive-integer?
                                       (list/c exact-positive-integer?
                                               exact-positive-integer?))]
                    [#:scale scale (list/c (and/c (real-in 0 1) positive?)
                                           (and/c (real-in 0 1) positive?))
                             '(0.08 1.0)]
                    [#:ratio ratio (list/c (and/c real? positive?)
                                           (and/c real? positive?))
                             '(3/4 4/3)]
                    [#:flip-p flip-p (real-in 0 1) 0.5]
                    [#:jitter jitter (list/c (and/c real? (>=/c 0))
                                             (and/c real? (>=/c 0))
                                             (and/c real? (>=/c 0))
                                             (real-in 0 0.5))
                              '(0.4 0.4 0.2 0.1)]
                    [#:jitter-p jitter-p (real-in 0 1) 0.8]
                    [#:gray-p gray-p (real-in 0 1) 0.2]
                    [#:solarize-p solarize-p (real-in 0 1) 0.0]
                    [#:mean mean (or/c #f (list/c real? real? real?)) #f]
                    [#:std std (or/c #f (list/c (and/c real? positive?)
                                                (and/c real? positive?)
                                                (and/c real? positive?)))
                           #f])
         crop-view?]{
One view of a self-supervised multi-crop, applied as
@racket[(_view images #:generator generator)] to a three-channel uint8 or
float batch: a uint8 batch is scaled to @racket[0] to @racket[1], then
@racket[random-affine-crop] to @racket[size] with @racket[scale],
@racket[ratio] and @racket[flip-p], @racket[random-color-jitter] with the
@racket[jitter] strengths (brightness, contrast, saturation, hue) at
@racket[jitter-p], @racket[random-grayscale] at @racket[gray-p],
@racket[random-solarize] at 0.5 with @racket[solarize-p], and last the
normalisation by @racket[mean] and @racket[std] when given. A step of
probability 0 is skipped and draws nothing.
}

@defproc[(crop-view? [v any/c]) boolean?]{
Recognises a @racket[crop-view].
}

@defproc[(multi-crop [images tensor?]
                     [globals (non-empty-listof crop-view?)]
                     [locals (listof crop-view?)]
                     [#:generator generator (or/c generator? #f) #f])
         (values tensor? (or/c #f tensor?))]{
DINO's multi-crop of a three-channel uint8 or float batch of @tt{N}
images: each view of @racket[globals], then each of @racket[locals],
applied in turn, and each group concatenated view by view into a
@tt{[V·N 3 S S]} batch, @racket[#f] for no @racket[locals]. The views of a
group share one size.

@torch-examples[
(require torch/vision/augment)
(define images (to-dtype (* (rand 8 3 32 32) 255) 'uint8))
(define-values (big small)
  (multi-crop images
              (list (crop-view #:size 32 #:scale '(0.4 1.0))
                    (crop-view #:size 32 #:scale '(0.4 1.0) #:solarize-p 0.2))
              (for/list ([_ (in-range 6)])
                (crop-view #:size 16 #:scale '(0.05 0.4)))
              #:generator (make-generator 0)))
(list (shape big) (shape small))
]}

@section{Reading images}

@defmodule[torch/vision/image]

JPEG and PNG decoding into a @racket['uint8] tensor of shape
@tt{[C H W]}, torchvision's @tt{decode_image} layout. JPEGs decode
through @hyperlink["https://libjpeg-turbo.org"]{libjpeg-turbo} with
torchvision's settings, to exactly torchvision's pixels. PNGs decode
through @hyperlink["https://github.com/nothings/stb"]{stb_image}, to
exactly torchvision's pixels in the @racket['unchanged] and
@racket['rgb] modes.

Baseline, progressive and arithmetic-coded JPEGs decode; 12-bit ones do
not. A CMYK JPEG keeps its four channels as stored in
@racket['unchanged] mode, as torchvision's does, and the other modes
convert them. A 16-bit PNG is reduced to 8 bits. EXIF orientation is
ignored, as it is by @tt{decode_image} by default.

@defproc[(decode-image [bs bytes?]
                       [#:mode mode (or/c 'unchanged 'gray 'gray-alpha
                                          'rgb 'rgba)
                               'unchanged]
                       [#:device device (or/c #f device/c) #f])
         tensor?]{
Decodes the encoded image @racket[bs], which must not be empty, on the
CPU and moves it to @racket[device], or else to the default device.
@racket['unchanged] keeps the channels the file stores, except that a
palette PNG comes back as RGB, or RGBA with a transparency chunk; the
other modes convert to one, two, three or four channels, the way
torchvision's @tt{ImageReadMode} does: a JPEG's gray is its luma
channel, a PNG's stb's integer luma @tt{(77r + 150g + 29b) >> 8}, and
alpha is opaque where the file has none. What is not a JPEG or a PNG, or is
truncated, is an error naming the reason. So is an image of more than
178,956,970 pixels, Pillow's decompression-bomb limit, which is refused
from its header before any pixel is decoded, so a small file cannot
claim gigabytes of memory. The result is a channels-last view of the
decoded @tt{[H W C]} buffer, as torchvision's is: @tt{view} on it
raises, so flatten it with @racket[reshape].
}

@defproc[(read-image [path path-string?]
                     [#:mode mode (or/c 'unchanged 'gray 'gray-alpha
                                        'rgb 'rgba)
                             'unchanged]
                     [#:device device (or/c #f device/c) #f])
         tensor?]{
@racket[decode-image] on the contents of the file at @racket[path], so a
channels-last view as well.
}

@section{Image folders}

@defmodule[torch/vision/image-folder]

torchvision's @tt{ImageFolder}: a dataset over a directory with one
subdirectory per class, the classes labelled in the order of their names.

@racketblock[
(define train (image-folder "hymenoptera_data/train"))
(image-folder-classes "hymenoptera_data/train")
]

@defproc[(image-folder [root path-string?]
                       [#:transform transform (-> tensor? tensor?) values]
                       [#:extensions extensions (listof string?)
                                     '(".jpg" ".jpeg" ".png")]
                       [#:device device (or/c #f device/c) #f])
         image-folder?]{
A dataset of every file under @racket[root]'s class directories whose
name ends in one of @racket[extensions], ignoring case. An item is the
image decoded as RGB by @racket[read-image] on @racket[device] and passed
through @racket[transform], and its label as an int64 scalar. The files
are listed once, at construction; each is decoded when it is asked for.
}

@defproc[(image-folder? [v any/c]) boolean?]{
The predicate.
}

@defproc[(image-folder-classes [root path-string?]) (listof string?)]{
The names of @racket[root]'s subdirectories in sorted order, so the class
labelled @racket[i] is the @racket[i]th.
}

@defproc[(image-folder-samples [root path-string?]
                               [#:extensions extensions (listof string?)
                                             '(".jpg" ".jpeg" ".png")])
         (listof (cons/c path? exact-nonnegative-integer?))]{
Every image file and its label, class by class, each class's files in
the order of their paths. Symbolic links to directories are not
followed, so a link back up the tree cannot loop.
}

@section{Ants and bees}

@defmodule[torch/vision/hymenoptera]

The dataset of PyTorch's transfer-learning tutorial: photographs of ants
and bees from ImageNet, 244 for training and 153 for validation. The
archive is fetched once from @tt{download.pytorch.org}, checked against
its size and SHA-256, and unpacked into the cache directory (or
@envvar{RKTORCH_HYMENOPTERA_DIR}); @envvar{RKTORCH_HYMENOPTERA_URL} points
at a mirror. Downloaded on demand, not distributed by rktorch: ImageNet's
terms allow its photographs only for non-commercial research and education.

@defproc[(hymenoptera-dataset [split (or/c 'train 'val)]
                              [#:transform transform (-> tensor? tensor?) values]
                              [#:device device (or/c #f device/c) #f])
         image-folder?]{
The split as an @racket[image-folder]: ants are label 0 and bees label 1.
}

@defproc[(hymenoptera-root) path?]{
The unpacked @filepath{hymenoptera_data} directory, fetching it first
when the cache lacks it.
}

@defproc[(hymenoptera-cached?) boolean?]{
Whether the unpacked tree is already in the cache.
}

@section{Pretrained weights}

@defmodule[torch/vision/weights]

torchvision's ImageNet weights, as the safetensors files timm publishes
on Hugging Face (@tt{timm/resnet18.tv_in1k} and its siblings), each
pinned to one commit; @filepath{scripts/check-weights.py} confirms they
hold torchvision's tensors, bit for bit. A checkpoint is fetched the first
time it is asked for, checked against the size and SHA-256 recorded in
the module before it reaches the cache, and read from the cache after
that. A text file beside it records where the weights came
from and their licence, torchvision's BSD-3-Clause.
@envvar{RKTORCH_WEIGHTS_DIR} moves the cache and
@envvar{RKTORCH_WEIGHTS_URL} points at a Hugging Face mirror, which keeps
the hub's layout, @tt{REPO/resolve/REVISION/model.safetensors}; see
@secref["downloads"] for one with a self-signed certificate. The files
keep torchvision's key names, and a model loads one with
@racket[load-state!]'s @racket[#:rename].

VGG-16's convolutional features, all that style transfer uses, are the
first 56 MiB of a 528 MiB file whose rest is the classifier. Only those
bytes are fetched, with an HTTP range request, and checked against their
own recorded size and SHA-256; a mirror that ignores the range, such as a
@tt{file:} one, is read no further than them; the cached file is a safetensors file of the
@tt{features.*} entries alone.

@defthing[pretrained-weights-names (listof symbol?)]{
The published checkpoints, torchvision's @tt{IMAGENET1K_V1} weights:
@racket['resnet18-imagenet1k-v1], @racket['resnet34-imagenet1k-v1] and
@racket['resnet50-imagenet1k-v1] for the ResNets, and
@racket['vgg16-features-imagenet1k-v1] for VGG-16's features.
}

@defproc[(pretrained-weights [name symbol?]) path?]{
The path of the cached checkpoint @racket[name], fetching it first when
the cache lacks it. A server's 429 or 5xx answer and a dropped connection
are retried up to three times. Any other status, or a download whose size or
checksum differs from the published file, is an error, and nothing is kept.
}

@defproc[(pretrained-weights-cached? [name symbol?]) boolean?]{
Whether @racket[name] is already in the cache, so a caller can decide
whether to trigger the fetch; the tests only touch cached weights.
}

@section{Images}

@defmodule[torch/vision/ppm]

Sample grids as image files without a dependency: the binary PPM format
(@tt{P6}) is a one-line header followed by one byte per channel, which every
image viewer and converter reads.

@racketblock[
(write-ppm "samples.ppm" (image-grid samples #:columns 10) #:range '(-1 1))
]

@defproc[(image-grid [images tensor?]
                     [#:columns columns exact-positive-integer? 8]
                     [#:padding padding exact-nonnegative-integer? 2]
                     [#:pad-value pad-value (fill-value/c (dtype images)) 0])
         tensor?]{
Lays the @tt{[N C H W]} batch @racket[images], a rank-4 tensor with at
least one image and no zero dimension, out as one @tt{[C H' W']} image,
@racket[columns] across
and @racket[padding] pixels of @racket[pad-value] around every image, on
the device the batch lives on. One channel becomes three. A batch of one
image comes back as that image, with no border, which is what
@tt{make_grid} returns there. The layout is torchvision's
@tt{make_grid}. @racket[pad-value] must satisfy @racket[fill-value/c] at
the batch's dtype, so a uint8 batch takes 0 through 255. The grid is built
under @racket[with-no-grad], as @tt{make_grid} is decorated with
@tt{no_grad}: it is a picture of the batch, not a step in its graph. The one-image case returns the batch's own image, so there it
carries whatever the batch carried, again as @tt{make_grid} does.
}

@defproc[(write-ppm [path path-string?]
                    [image tensor?]
                    [#:range range (list/c real? real?) '(0 1)])
         void?]{
Writes the @tt{[3 H W]} tensor @racket[image], whose @tt{H} and @tt{W}
are the positive dimensions its header states, to @racket[path]. A float
image is quantized the way torchvision's @tt{save_image} does, with
@racket[range] naming the values that map to 0 and 255, its first below
its second and both finite, so a dataset in @tt{[-1, 1]} passes
@racket['(-1 1)]; a uint8
image is written as it is. @racket[image] is a float tensor, one of
@racket['float16], @racket['bfloat16], @racket['float32] and
@racket['float64], or a @racket['uint8] one: an integer or boolean image
has no range the transform can read, and under the default
@racket[range] a 0-to-255 integer image would quantize to white rather
than to itself.
}
