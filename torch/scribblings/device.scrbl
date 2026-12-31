#lang scribble/manual

@(require "common.rkt"
          torch/scribblings/labels
          (for-label (only-in setup/dirs find-share-dir) torch/data/loader))

@title{Devices and dtypes}

@defmodule[torch #:link-target? #f]

@defproc*[([(to [x (or/c tensor? to-able?)] [target (or/c device/c dtype/c)])
            (or/c tensor? to-able?)]
           [(to [x (or/c tensor? to-able?)] [target device/c] [dtype dtype/c])
            (or/c tensor? to-able?)])]{
PyTorch's @tt{.to}: moves @racket[x] to a device, casts it to a dtype, or
both in one native hop. A device target is any @racket[device/c] form,
@racket['cuda], @racket[(device 'cuda 1)], or a @racket[device?] value; a
dtype target is any @racket[dtype/c]. As in Python, the dtype may follow a
device target but a dtype target stands alone, and a cast to a narrower
integer wraps.

@racketblock[
(to x (device 'cuda))
(to x 'float64)
(to x 'cuda 'float32)
(~> x (to 'cuda))
]

For a tensor, the result is a new tensor and @racket[x] is untouched, except
that when nothing would change the result is @racket[x] itself, as
@tt{x.to("cpu") is x} in PyTorch. The identity matters for the
memory ledger: a second wrapper over aliased storage would be charged twice
(see @racket[native-memory-use]).

For a layer, or any value with @racket[prop:to], the move happens in place
and returns @racket[x]. Every layer from @racket[torch/nn] is
@racket[to-able?]: each of its @racket[parameters] and @racket[buffers] is
rebound to the moved storage under the same object, so references held by
the caller, by optimizers, and by the layer tree all stay valid; an
accumulated gradient moves along, and the parameter stays a
requires-grad leaf. Plain tensor fields are not moved, just as PyTorch
leaves plain tensor attributes where they are; register such a tensor with
@racket[Buffer] to have it follow the layer. A layer's dtype target must be
floating-point, one of @racket['float32], @racket['float64],
@racket['float16], @racket['bfloat16], as
@tt{nn.Module.to} only accepts floating-point or complex dtypes, and as
there it reaches only the floating-point parameters and buffers: an
@racket['int64] counter or a @racket['bool] mask registered with
@racket[Buffer] keeps its dtype and changes device alone.

Optimizer state follows: @racket[adam] creates its moments on the
parameter's device and dtype at the first @racket[step!], and a moment
created before a later move is brought to the parameter at the next step,
so a model may be moved at any point of training. One rule carries over
from PyTorch: a move that fails part-way, for example on a CUDA
out-of-memory error, leaves the layer with some parameters moved and some
not.

@racketblock[
(define model (Linear 784 10))
(load-state! model "mnist.safetensors")
(to model (device 'cuda))
]

@racket[to-device] and @racket[to-dtype] are the single-axis primitives
underneath @racket[to]; both share its identity behaviour.
}

@defthing[device/c contract?]{
A device designator: a @racket[device?] value, one of @racket['cpu],
@racket['cuda], @racket['mps], or @racket[(list 'cuda index)].
}

@defthing[dtype/c contract?]{
One of @racket['float32], @racket['float64], @racket['float16],
@racket['bfloat16], @racket['int64], @racket['int32], @racket['int16],
@racket['int8], @racket['uint8], @racket['bool].
}

@section{Half precision}

The 16-bit floats are dtypes like any other: @racket['float16] is IEEE
half, with ten mantissa bits and a largest value of 65504, and
@racket['bfloat16] keeps float32's exponent with seven mantissa bits, so it
holds float32's range at a quarter of the precision. Every constructor
takes them, @racket[to] casts to and from them, a layer moves to them, and
values read back through float32, so @racket[tensor->list] and
@racket[item] are exact for what the tensor holds. The safetensors
container writes them as @tt{F16} and @tt{BF16}.

Training in half precision is done the way PyTorch does it: the parameters
stay @racket['float32] and the forward runs under autocast, which casts the
matrix multiplications and convolutions to the half dtype and runs the ops
on PyTorch's float32 list in float32: softmax, the losses, the norms,
@tt{sum} and a few other reductions. An op on neither list keeps its
input's dtype, so the @tt{mean} of a half tensor is half; reduce with a
listed op, or cast first, where the precision matters.
The 3090 Ti and its generation run @racket['bfloat16] on tensor cores with
float32's range, so no loss scaling is needed; @racket['float16] is the
choice for inference and storage.

@racketblock[
(for ([(xb yb) (in-dataloader loader)])
  (zero-grads! opt)
  (define loss
    (with-autocast #:device 'cuda
      (cross-entropy (net xb) yb)))
  (backward! loss)
  (step! opt))
]

@defform[(with-autocast maybe-device maybe-dtype maybe-cache body ...+)
         #:grammar [(maybe-device (code:line) (code:line #:device device))
                    (maybe-dtype (code:line) (code:line #:dtype dtype))
                    (maybe-cache (code:line) (code:line #:cache-enabled? cache?))]]{
Runs the body with autocast on for @racket[device], which is a device type
or a @racket[device?] value and defaults to the default device, in
@racket[dtype]. Without @racket[#:dtype] it is @racket['bfloat16], or
@racket['float16] on a CUDA device that @racket[cuda-bfloat16-supported?]
rejects; torch's default on CUDA is @racket['float16] on every device. Leaving
the body puts back whatever was there before, so the form nests. The state
is kept per device type. A thread made with @racket[#:pool 'own] has its
own. Coroutine threads share one, so while one of them is inside the form,
tensor operations that another one runs are autocast too; keep them out of
the extent. Threads of a shared parallel thread pool share that of the pool
thread running them. Run
@racket[backward!] outside the form, as PyTorch recommends: the gradients
arrive in the parameters' own dtype either way.

While @racket[cache?] is true, each float32 leaf weight that requires grad is
cast once and the cast reused for the rest of the extent, so a weight updated
in place inside the body, by @racket[step!] say, reaches later ops at its old
value; pass @racket[#f] to cast it afresh each time. It defaults to the
current flag, as torch's @tt{cache_enabled=None}: @racket[#t] outside every
extent, and an enclosing form's @racket[#f] inside one. The flag is the
thread's for every device type, and leaving the body restores it.
}

@defproc[(call-with-autocast [thunk (-> any)]
                             [#:device device (or/c 'cpu 'cuda 'mps device?)
                              (default-device)]
                             [#:dtype dtype (or/c 'float16 'bfloat16) 'bfloat16]
                             [#:cache-enabled? cache? boolean?
                              (autocast-cache-enabled?)])
         any]{
The procedure form of @racket[with-autocast], with its default dtype: the
@racket['bfloat16] shown becomes @racket['float16] on a CUDA device
@racket[cuda-bfloat16-supported?] rejects.
}

@defproc[(autocast-enabled? [device (or/c 'cpu 'cuda 'mps device?) (default-device)])
         boolean?]{
Whether autocast is on for @racket[device] in the calling thread's state,
which a thread made with @racket[#:pool 'own] keeps for itself and other
threads share as @racket[with-autocast] describes.
}

@defproc[(autocast-cache-enabled?) boolean?]{
Whether autocast reuses its weight casts within an extent in the calling
thread, as @racket[with-autocast]'s @racket[#:cache-enabled?] sets it;
@racket[#t] outside every extent.
}

@defproc[(autocast-dtype [device (or/c 'cpu 'cuda 'mps device?) (default-device)])
         (or/c 'float16 'bfloat16)]{
The dtype autocast casts to on @racket[device], set or not; the process
default is @racket['float16] for CUDA and @racket['bfloat16] for the CPU.
}

@defproc[(tensor->bytes [t tensor?]) bytes?]{
The element bytes of @racket[t] as they are, row-major in its own dtype and
the host's byte order: the safetensors payload, and the only way a 16-bit
float leaves the process without widening.
}

@defproc[(bytes->tensor [bs bytes?] [dtype dtype/c]
                        [shape (listof exact-nonnegative-integer?)]
                        [#:device device (or/c #f device/c) #f])
         tensor?]{
The inverse of @racket[tensor->bytes]: a tensor of @racket[dtype] and
@racket[shape] over a copy of @racket[bs], whose length must be the
element count times the element size. It lands on @racket[device], or on
the default device when that is @racket[#f]. Naming the device decodes
somewhere the default cannot hold the dtype --- an @tt{F64} payload while
the default is MPS --- without changing the default, which every thread in
the process shares.
}

@defthing[prop:to struct-type-property?]{
A structure type property whose value is a procedure of three arguments,
the instance, a @racket[device?] or @racket[#f], and a dtype symbol or
@racket[#f], at least one of which is supplied. It is called by
@racket[to] to move the instance and must return the moved value. Layers
receive it through @racket[gen:layer]; a container of tensors outside the
layer system can implement it directly.
}

@defproc[(to-able? [v any/c]) boolean?]{
Recognises values carrying @racket[prop:to].
}

@defproc[(to-device [t tensor?] [dev device/c]) tensor?]{
Equivalent to @racket[(to t dev)].
}

@defproc[(to-dtype [t tensor?] [dtype dtype/c]) tensor?]{
Equivalent to @racket[(to t dtype)].
}

@section[#:tag "grad-scaling"]{Gradient scaling}

@defmodule[torch/nn #:link-target? #f]

A gradient scaler is @tt{torch.amp.GradScaler}: under
@racket['float16] autocast, small gradients underflow, so the loss is
multiplied by a large power of two before @racket[backward!] and the
gradients are divided by it again before the step. Unscale before clipping,
so the clip sees the true gradients. A step whose gradients hold an inf or a
NaN is skipped and the scale backs off; after @racket[growth-interval]
finite steps in a row it grows. A fused @racket[sgd], @racket[adam] or
@racket[adamw] reads the scale and the inf flag on the device, so a scaled
step makes no host read; any other optimizer reads the flag once per step.
Scaling by a power of two commutes with rounding, so the unscaled gradients
are the unscaled run's bits.

@torch-examples[
(define net (Linear 3 1))
(define twin (layer-copy net))
(define opt (sgd (parameters net) #:lr 0.1))
(define x (randn 4 3))
(define scaler (grad-scaler #:device 'cpu))
(backward! (grad-scaler-scale-loss scaler (sum (net x))))
(grad-scaler-unscale! scaler opt)
(backward! (sum (twin x)))
(equal? (map tensor->list (map grad (parameters net)))
        (map tensor->list (map grad (parameters twin))))
(clip-grad-norm! (parameters net) 1.0)
(grad-scaler-step! scaler opt)
(grad-scaler-update! scaler)
(grad-scaler-scale scaler)
]

@defproc[(grad-scaler [#:device device (or/c 'cpu 'cuda 'mps device?) 'cuda]
                      [#:init-scale init-scale (>/c 0) 65536.0]
                      [#:growth-factor growth-factor (>/c 1) 2.0]
                      [#:backoff-factor backoff-factor (and/c (>/c 0) (</c 1)) 0.5]
                      [#:growth-interval growth-interval exact-positive-integer? 2000]
                      [#:enabled? enabled? boolean? #t])
         grad-scaler?]{
A scaler for @racket[device]'s gradients. The scale is created on the device
of the first loss it scales. A fused optimizer's step under the scaler assumes
its parameters are on that device. A @racket['cuda] scaler without CUDA logs a
warning to @racket['rktorch-amp] and is disabled; a disabled scaler answers
its loss as it is and steps as @racket[step!] does.
}

@deftogether[(@defproc[(grad-scaler? [v any/c]) boolean?]
              @defproc[(grad-scaler-scale [s grad-scaler?]) real?]
              @defproc[(grad-scaler-enabled? [s grad-scaler?]) boolean?])]{
A scaler, its current scale (@tt{get_scale}, read to the host; 1.0 when
disabled), and whether it scales.
}

@defproc[(grad-scaler-scale-loss [s grad-scaler?] [loss tensor?]) tensor?]{
@racket[loss] times the scale, on @racket[loss]'s device, @tt{scaler.scale(loss)}.
}

@defproc[(grad-scaler-unscale! [s grad-scaler?] [opt optimizer?]) void?]{
Divides the gradients of @racket[opt]'s parameters by the scale in place and
records whether any is non-finite, @tt{unscale_}. It raises on
@racket['float16] gradients, as torch does. Calling it twice before
@racket[grad-scaler-update!], or after @racket[grad-scaler-step!], is a
contract violation, as is calling it before any loss was scaled.
}

@defproc[(grad-scaler-step! [s grad-scaler?] [opt optimizer?]) void?]{
Unscales if @racket[grad-scaler-unscale!] has not, then steps @racket[opt]
unless a gradient was non-finite, @tt{scaler.step(opt)}. It answers nothing,
so a skipped step is not reported.
}

@defproc[(grad-scaler-update! [s grad-scaler?] [new-scale (or/c #f (>/c 0)) #f])
         void?]{
Backs the scale off after a skipped step and grows it after
@racket[growth-interval] finite ones, or sets it to @racket[new-scale],
@tt{scaler.update()}. An update before any loss was scaled is a contract
violation, as is one with no @racket[new-scale] and no unscale or step since
the last.
}

@section[#:tag "determinism"]{Determinism}

PyTorch's determinism switches, all off by default. Each is a flag of
libtorch's process-wide context, seen by every thread and place from the
next op on, so they are setters rather than parameters: set them at the top
of a program.

@racketblock[
(manual-seed! 0)
(use-deterministic-algorithms! #t)
]

@defproc[(use-deterministic-algorithms! [on? boolean?]
                                        [#:warn-only? warn-only? boolean? #f])
         void?]{
@tt{torch.use_deterministic_algorithms}. With @racket[on?], an op uses its
deterministic implementation, and an op with none, such as the CUDA
backward of @racketidfont{adaptive-avg-pool2d}, raises @racket[exn:fail]
with libtorch's message. With @racket[warn-only?] as well, such an op runs,
and libtorch warns on the process's standard error, not on
@racket[current-error-port]. @racket[warn-only?] is stored even when
@racket[on?] is @racket[#f]. Both start off.}

@deftogether[(@defproc[(deterministic-algorithms-enabled?) boolean?]
              @defproc[(deterministic-algorithms-warn-only?) boolean?])]{
The two values @racket[use-deterministic-algorithms!] last stored:
@tt{torch.are_deterministic_algorithms_enabled()} and
@tt{torch.is_deterministic_algorithms_warn_only_enabled()}.

@torch-examples[(deterministic-algorithms-enabled?)]}

@deftogether[(@defproc[(cudnn-deterministic?) boolean?]
              @defproc[(set-cudnn-deterministic! [on? boolean?]) void?])]{
@tt{torch.backends.cudnn.deterministic}: cuDNN picks only deterministic
convolution algorithms. Every other op, @racketidfont{index-add!} among them, is
left as it was. Without CUDA the flag is stored and changes nothing.}

@deftogether[(@defproc[(cudnn-benchmark?) boolean?]
              @defproc[(set-cudnn-benchmark! [on? boolean?]) void?])]{
@tt{torch.backends.cudnn.benchmark}: cuDNN times its candidate algorithms
for each new convolution shape and keeps the fastest. Without CUDA the flag
is stored and changes nothing.}

@section[#:tag "float32-precision"]{Float32 precision}

PyTorch's TF32 switches, process-wide flags like the determinism switches
(@secref["determinism"]). TF32 keeps 10 of float32's 23 mantissa bits, on CUDA GPUs of compute
capability 8.0 and later. By default matmuls run in float32 and cuDNN in
TF32. @tt{TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1} at process start makes
@racket['high] the starting precision.

@defproc[(set-float32-matmul-precision!
          [precision (or/c 'highest 'high 'medium)])
         void?]{
@tt{torch.set_float32_matmul_precision}. With @racket['highest], float32
matmuls compute in float32. @racket['high] lets cuBLAS use TF32 and sets
@racket[cuda-matmul-allow-tf32?]. On CUDA, @racket['medium] is
@racket['high]. On a CPU with AVX-512, @racket['medium] also lets oneDNN
compute in bfloat16. Convolutions follow @racket[cudnn-allow-tf32?]
instead.}

@defproc[(float32-matmul-precision) (or/c 'highest 'high 'medium)]{
@tt{torch.get_float32_matmul_precision()}. As in PyTorch, it raises
@racket[exn:fail] in the states @racket[set-cuda-matmul-allow-tf32!]
describes.

@torch-examples[(float32-matmul-precision)]}

@deftogether[(@defproc[(cuda-matmul-allow-tf32?) boolean?]
              @defproc[(set-cuda-matmul-allow-tf32! [on? boolean?]) void?])]{
@tt{torch.backends.cuda.matmul.allow_tf32}: whether cuBLAS may use TF32
for float32 matmuls. Setting the precision turns it on for @racket['high]
or @racket['medium] and off for @racket['highest]. From @racket['highest],
turning it on sets the precision to @racket['high], and turning it off
again returns it to @racket['highest]. After
@racket[(set-float32-matmul-precision! 'high)], turning it off, or after
@racket['medium], setting it either way, leaves the flag as set and
@racket[float32-matmul-precision] raising until the precision is set again.

@torch-examples[
(set-cuda-matmul-allow-tf32! #t)
(float32-matmul-precision)
(set-cuda-matmul-allow-tf32! #f)
(float32-matmul-precision)]}

@deftogether[(@defproc[(cudnn-allow-tf32?) boolean?]
              @defproc[(set-cudnn-allow-tf32! [on? boolean?]) void?])]{
@tt{torch.backends.cudnn.allow_tf32}: whether cuDNN convolutions and RNNs
may use TF32. On by default. Without CUDA the flag is stored and read
back, and changes nothing.

@torch-examples[(cudnn-allow-tf32?)]}

@defproc[(cpu-capability) symbol?]{
@tt{torch.backends.cpu.get_cpu_capability()}, lowercased with a space as a
hyphen: the vector instruction set ATen's CPU kernels dispatch to,
@racket['default], @racket['avx2] or @racket['avx512] on x86
(@racket['sve256], @racket['vsx], @racket['z-vector] elsewhere). @tt{ATEN_CPU_CAPABILITY} at process start
lowers it. Fixed for the process.

@torch-examples[(cpu-capability)]}

@section{Choosing a device}

@defproc*[([(device [t tensor?]) device?]
           [(device [kind (or/c 'cpu 'cuda 'mps)]
                    [index exact-nonnegative-integer? 0])
            device?])]{
Given a tensor, answers where its storage lives, as Python's
@tt{t.device}; @racket[tensor-device] is the same query under the longer
name. Given a device kind, builds a device value, as
@tt{torch.device("cuda", 1)}: @racket[index] selects among CUDA devices and
must be @racket[0] for @racket['cpu] and @racket['mps]. Supplying an index
when querying a tensor is a contract error.

@torch-examples[
(device (tensor '(1.0 2.0)))
(device 'cpu)
]}

@defproc[(device? [v any/c]) boolean?]{
Whether @racket[v] is a device value, as answered by @racket[device],
@racket[cpu-device], @racket[cuda-device], @racket[mps-device] and
@racket[accelerator-if-available].}

@deftogether[(@defproc[(cpu-device) device?]
              @defproc[(cuda-device [index exact-nonnegative-integer? 0]) device?]
              @defproc[(mps-device) device?])]{
The CPU, the CUDA device at @racket[index], and Apple's Metal device, as
values; @racket[(device 'cuda 1)] is the same as @racket[(cuda-device 1)].

@torch-examples[(cpu-device)]}

@defproc[(device-type [dev device?]) (or/c 'cpu 'cuda 'mps)]{
Which kind of device @racket[dev] is. A training step that wants autocast
only on CUDA asks this of the batch's device.

@torch-examples[(device-type (device (zeros 1)))]}

@deftogether[(@defproc[(cuda-available?) boolean?]
              @defproc[(mps-available?) boolean?])]{
Whether libtorch sees a CUDA device, and a Metal device, as Python's
@tt{torch.cuda.is_available()} and @tt{torch.backends.mps.is_available()}.
Neither allocates, and a virtual machine may advertise MPS it can't use. On
Linux, @racket[cuda-available?] is also @racket[#f] whenever the CPU library is
the one loaded; see @secref["cuda-library"].}

@defproc[(cuda-bfloat16-supported? [index exact-nonnegative-integer?
                                           @#,elem{the default device's CUDA index}])
         boolean?]{
@tt{torch.cuda.is_bf16_supported(including_emulation=False)}: compute
capability 8.0 or above, for the CUDA device @racket[index], which defaults to
the default device's index when that is CUDA and 0 otherwise. @racket[#f]
without CUDA or for an index past the device count.}

@defproc[(cuda-if-available) device?]{
The first CUDA device when one is present, else the CPU;
@racket[accelerator-if-available] also considers Metal.}

@defproc[(mps-if-available) device?]{
The Metal device when it is available and can allocate, else the CPU. It
shares @racket[accelerator-if-available]'s check.}

@deftogether[(@defproc[(default-device) device?]
              @defproc[(set-default-device! [dev device/c]) void?])]{
The process default device --- where a constructor allocates when given
no @racket[#:device] --- and its setter. @racket[with-default-device]
scopes the same setting to a body, which is usually what a program wants;
the setter is for a script that picks a device once at the top.

@torch-examples[(default-device)]}

@defproc[(accelerator-if-available) device?]{
CUDA when it is present, else Metal when it can allocate, else the CPU. The
first time it would answer @racket[(mps-device)] it allocates one element
there, once per instance of the library; if that fails it answers
@racket[(cpu-device)] and logs why on the topic @racket['rktorch-device], at
@racket['warning] for an out-of-memory error and @racket['error] otherwise.
An invalid memory reference there is raised instead, by this call and by
every later one.}

@defform[(with-default-device dev body ...+)]{
Evaluates @racket[body] with @racket[dev] as the process default device, so
every tensor constructed inside, a model's parameters and a batch alike, is
allocated there. Answers the last result.

Paired with @racket[accelerator-if-available] this is what lets one
training loop run on a GPU where there is one and the CPU otherwise,
without being rewritten:

@racketblock[
(with-default-device (accelerator-if-available)
  (code:comment "everything built here lives on the chosen device")
  (void))
]}

@section[#:tag "cuda-library"]{The CUDA library}

On Linux, @tt{torch} depends on a CPU build of libtorch. The CUDA build is a
package of its own, @tt{torch-cuda-x86_64-linux}, for x86_64 only; it is not on
the package catalog yet. When it is installed, @racketmodname[torch] loads the
CUDA build if the machine has

@itemlist[

 @item{an NVIDIA driver of version 580 or later, which CUDA 13.0 needs, and}

 @item{at least one GPU of compute capability 7.5 (Turing) or later.}

]

Otherwise it loads the CPU build, @racket[(cuda-available?)] is @racket[#f],
and one line on the topic @racket['rktorch-native], at @racket['error], says
why. Besides a driver or a GPU too old, the reasons are a missing driver, no
visible GPU (as when
@envvar{CUDA_VISIBLE_DEVICES} is empty), an error from the driver, a driver
that crashes or does not answer within 20 seconds, and a CUDA package with a
file missing. With no CPU build installed either, requiring
@racketmodname[torch] raises instead, and so does a CUDA build that will not
load on a usable driver.

Installing the package also downloads NVIDIA's CUDA libraries from PyPI, at fixed
versions, under
@hyperlink["https://docs.nvidia.com/cuda/eula/"]{NVIDIA's licences}: 2.2 GB to
download and 3.0 GB on disk. This happens on a machine without a GPU too. If the
download fails, the install goes on without them and says why, and
@racketmodname[torch] uses the CPU build. To download what is missing for the
current user, run

@commandline{racket -l torch/fetch-cuda}

When the package is in installation scope, download what is missing for every
user, with the rights to write there, by running

@commandline{raco setup --pkgs torch-cuda-x86_64-linux}

Updating @tt{torch} alone leaves the CUDA package as it is, and a CUDA build that
does not match @tt{torch} does not load, so update the two together:

@commandline{raco pkg update torch torch-cuda-x86_64-linux}

The libraries are kept in the @tt{torch-cuda} directory of
@racket[(find-system-path 'addon-dir)], or of @racket[(find-share-dir)] when the
package was installed in installation scope. Updating the package downloads only
those whose version changed, and keeps the old ones. A download that was killed
leaves its partial files, and removing the package leaves everything there. To
free the space, delete the whole @tt{torch-cuda} directory; if the package is
still installed, either command above downloads the libraries again.

The driver is asked in a short-lived Racket process of its own, and only when
the CUDA package is installed. The places of a process share the answer; two
that load @racketmodname[torch] at the same moment may each ask. A library staged in a
checkout is loaded as it is, without asking.

@section{Placement at construction}

@defproc*[([(zeros [dim exact-nonnegative-integer?] ...
                   [#:device device device/c] [#:dtype dtype dtype/c]
                   [#:requires-grad? requires-grad? boolean? #f]) tensor?]
           [(zeros [dims (listof exact-nonnegative-integer?)]
                   [#:device device device/c] [#:dtype dtype dtype/c]
                   [#:requires-grad? requires-grad? boolean? #f]) tensor?])]{
A tensor of zeros, with the dims as rest arguments or as one list, as
@tt{torch.zeros(2, 3)} and @tt{torch.zeros((2, 3))}. The device and dtype
default to the process default device and @racket['float32]; when given they
are chosen at native construction, so a tensor never takes a hop through
another device on its way to where it will live. With
@racket[#:requires-grad?] the result is marked as a leaf after construction,
which an integer dtype refuses as PyTorch does. @racket[ones], @racket[full],
@racket[randn], and @racket[rand] take the same arguments; the two random
constructors accept only a floating-point dtype and draw from the chosen
device's generator.

@racket[arange] and @racket[eye] take the same three keywords after their
positional arguments. @racket[arange] stays @racket['float32] by default, as
before; @racket[(arange n #:dtype 'int64)] is the index vector
@tt{torch.arange(n)} produces.
}

@defproc[(zeros-like [t tensor?]
                     [#:device device device/c] [#:dtype dtype dtype/c]
                     [#:requires-grad? requires-grad? boolean? #f])
         tensor?]{
Zeros with @racket[t]'s shape, device, and dtype unless overridden, as
@tt{torch.zeros_like}. @racket[ones-like], @racket[full-like] (which takes
the fill value after @racket[t]), @racket[randn-like], and @racket[rand-like]
are the same for their constructors. Optimizer state is the typical use: a
moment created by @racket[zeros-like] lives where its parameter does,
however the parameter got there.
}

@section{Native memory}

Every tensor's native storage is released by the library's reaper threads
after Racket's collector finds its handle unreachable. The ledger charges each allocation
to the collector as phantom bytes, so ordinary programs never call the
collector by hand. A training loop is the exception. Handles that survive
the collections of a step wait for a full one, and when Racket happens to
run a full collection in the middle of a forward pass, that pass's
intermediates are promoted to the oldest generation. Racket does not look
there again until the memory in use, @racket[n] bytes after that collection,
has grown by a further 8192·√@racket[n] bytes, which is a doubling at
64 MiB but only 8% at 10 GB. A whole step's storage stays behind until
then, and on a device already more than half full the next step runs out
first. The ledger therefore collects by itself,
in two places. The first is the trough of a training step:
@racket[backward!] has just released the graph, the forward pass's
intermediates are dead and little is live, so a full collection there
reclaims the most and promotes the least. When the ledger has grown by more
than a margin (between 256 MiB and 1 GiB) over its size after the previous
such collection, @racket[backward!] runs one before it returns and waits
until everything that collection found has been released; the collections are spaced so that they
take about 5% of wall-clock time. A program whose residue never reaches the
margin never sees one. A sampling or evaluation loop never calls
@racket[backward!]; its trough is the return of an outermost layer call
while gradients are off (see @racket[with-no-grad]), where nothing of the
forward pass outlives its result. That garbage is young, so a minor
collection is tried first and a full one takes only what survives, the two
sharing the same 5%. With gradients on the same moment is the peak of a
step, and nothing is done there. The second place is a backstop for code
with neither trough: when a device's live bytes pass its high-water mark,
the next allocation runs the same drained collection. Live bytes are the
larger of the ledger's total and the allocator's own figure, sampled as
allocation proceeds. On CUDA that figure is the bytes the caching allocator
has allocated, because storage that only the autograd graph still holds is
invisible to the ledger. On MPS it is the bytes the allocator has taken
from the driver, its cache included, because on unified memory that cache
is the machine's own memory. A collection frees tensors into the cache
without moving that figure, so on MPS a backstop collection whose drain
finished also empties the cache, at most once every five seconds, since
the next steps then take their memory from the driver again. The mark is a
share of the device's capacity, from @racket[cuda-memory-info] on CUDA and
@racket[mps-memory-info] on MPS, or @racket[native-memory-limit] when set.
The share is @racket[native-memory-fraction] when set, and otherwise 4/5 on
CUDA and 1/2 on MPS, whose capacity is the host's own memory: at 4/5 a
16 GB Mac swaps several gigabytes before the backstop engages.
A collection is never run within an eighth of the mark of the previous one,
measured in bytes allocated, and when a collection reclaims under 5% of the
mark that spacing doubles, so a working set that legitimately sits above
the mark is not collected on every step.

The mark belongs above the most a step needs at once. Below it, every step
crosses the mark on its way to its peak, and the backstop collects without
freeing anything the step can do without. On MPS the reading alone cannot
show this, because emptying the cache brings the driver's figure down
however little the collection freed, and the next step takes those bytes
straight back. So a release counts as reclaiming memory only once the
figure has stayed under the mark for a further mark's worth of allocation
and for the five seconds before the next release, and one whose bytes come
back sooner doubles the spacing as a fruitless collection does. That spaces such collections out, but they still buy
nothing: a mark that @racket['pressure-collections] in
@racket[finalizer-diagnostics] shows firing step after step is better
raised.

Dead tensors are released by reapers, parallel threads made with
@racket[#:pool 'own] when @racketmodname[torch] is instantiated in the main
place. The environment variable @tt{RKTORCH_REAPERS} sets how many, from 1
to 16, and 2 by default; it is read once, when the library loads. The first
tensor operation on any thread after a collection releases a batch of what
that collection found, at most 32 tensors, then wakes a reaper for the rest;
a tensor operation no longer yields after a collection. Nothing stops a
reaper while the program runs, and @racket[plumber-flush-all] leaves them
running. When the process exits, the reapers take no more tensors, and
@racket[exit] waits up to two seconds for the releases already under way, at
most 32 tensors a reaper, unless a collection waits for a release stuck in
native code. Dead tensors not yet released go with the process. Exit does
not stop a loader worker using the device, nor the releases of another
place, so either can still race the device's teardown.

Any other place starts no reapers. There a finalizer on the place's main OS
thread releases each dead tensor, and a coroutine thread's first tensor
operation that allocates or moves after each collection yields once, outside
any uninterruptible region, so that the finalizer thread runs.

The ledger also charges Racket's collector for what it cannot see. At every
trough, before collecting, it reads each device's allocator and charges the
bytes allocated there beyond the ledger's own total as one more phantom
charge for that device, and reads again after a collection that finished,
which may have freed storage only a dropped graph held. A device whose
allocator cannot answer at that moment keeps its previous charge. A
gradient is storage the backward pass wrote before any tensor pointed at
it, so taking it with @racket[grad] moves its bytes from this charge to the
ledger rather than charging them twice, and releasing that tensor moves
them back, since the parameter still holds the gradient. Storage that only the autograd graph or libtorch
itself holds reaches no tensor, so this is the only way the collector's own
schedule learns of it. It is read only at a trough, because a charge that
followed the graph through a forward pass would push Racket past its
trigger at the peak, the moment a full collection does the most harm. It is
read from the same figure as the backstop's, so on MPS the allocator's
cache is charged too. Between troughs the backstop's samples may lower the
charge but never raise it, so cache that new tensors reuse, or that a
release empties, is not charged twice. The charge is zero on the CPU, whose allocator keeps
no count, and @racket[native-memory-unaccounted] reports it.

Every knob above is a parameter, so a training script can tune the whole
policy for its own machine by wrapping its loop once:

@racketblock[
(parameterize ([native-memory-fraction 9/10]
               [native-collect-budget 1/50]
               [native-collect-margin (* 2 1024 1024 1024)])
  (train!))
]

Raising the fraction and the margin and lowering the budget all trade peak
memory for throughput. The defaults are deliberately cautious, and were
measured on one model on one card and, for MPS's share, on one 16 GB Mac,
so a machine with more memory than compute has room to relax them.

The mark can also be set without code, for an example runner, a script or
a REPL session: @envvar{RKTORCH_MEMORY_FRACTION} and
@envvar{RKTORCH_MEMORY_LIMIT} give @racket[native-memory-fraction] and
@racket[native-memory-limit] their initial values, read once when the
library is loaded, and a @racket[parameterize] still overrides them.

@commandline{RKTORCH_MEMORY_FRACTION=2/3 EPOCHS=1 racket examples/test/08-diffusion.rkt}

A value that is not a number in range stops the program with an error that
names the variable and what it was given, rather than leaving the default
in place.

The collections at the two troughs happen inside @racket[backward!] and a
layer call, where nothing at the call site suggests a pause. Code that
times those calls, or cannot afford the pause, turns both off with
@racket[native-collect-at-troughs]; the backstop still runs.

@defproc[(native-memory-use) (listof (cons/c device? exact-nonnegative-integer?))]{
Live native bytes per device as the ledger sees them: every handle not yet
released, at the byte count of its own extent. Views charge their full
extent, so shared storage is counted once per handle, and libtorch's own
internal allocations are absent.
}

@defproc[(native-memory-unaccounted)
         (listof (cons/c device? exact-nonnegative-integer?))]{
Per device, the bytes the allocator had allocated beyond the ledger's
total at the last trough: what the autograd graph, a retained graph, or
libtorch itself was holding that no tensor accounts for. Between training
steps it should stay near zero, so a figure that climbs from one step to
the next is a graph that is not being released, such as a missing
@racket[detach]. On MPS it includes the allocator's cache, which is host
memory there. Devices with nothing unaccounted are left out, and the CPU
never appears.
}

@defparam[native-memory-limit limit (or/c #f exact-positive-integer?)]{
The high-water mark in bytes for every device, overriding the capacity-
derived mark. @racket[#f], the default, defers to the device's capacity;
on a device whose capacity is unknown, such as the CPU, the default leaves
pressure collection off. @envvar{RKTORCH_MEMORY_LIMIT} sets the initial
value in MiB, rounded down to whole bytes.
}

@defparam[native-memory-fraction fraction
          (or/c #f (and/c real? positive? (<=/c 1)))]{
The share of every device's capacity the backstop treats as its
high-water mark. @racket[#f], the default, takes each device's own share:
@racket[4/5] on CUDA and @racket[1/2] on MPS, whose capacity is the host's
own memory. @envvar{RKTORCH_MEMORY_FRACTION} sets the initial value, as a
fraction such as @tt{1/2} or a decimal such as @tt{0.5}. Read at every
check, so it may be parameterized at any point in a run. Ignored where
@racket[native-memory-limit] is set or the capacity is unknown.
}

@defparam[native-collect-margin margin (or/c #f exact-positive-integer?)]{
How far in bytes the ledger may grow past its size after the previous
collection at a trough before another is due. @racket[#f], the default,
tracks that size itself, kept between 256 MiB and 1 GiB. A larger margin
collects less often and holds more.
}

@defparam[native-collect-budget budget (and/c real? positive?)]{
The share of wall-clock time collections at a trough may take, @racket[1/20]
by default. After one costing @racket[_t] the next waits @racket[_t] divided
by the budget, so a smaller budget spaces them further apart and a larger
one collects more eagerly.
}

@defparam[native-collect-at-troughs on? boolean?]{
Whether @racket[backward!] and the outermost layer call under
@racket[with-no-grad] collect at their return, @racket[#t] by default.
With it off neither does, and a loop that relied on them grows until the
backstop's mark catches it. Either way both still read the allocator for
the charge @racket[native-memory-unaccounted] reports, which costs no
pause.
}

@defproc[(mps-memory-info)
         (listof (cons/c (or/c 'allocated 'driver-allocated 'recommended-max)
                         exact-nonnegative-integer?))]{
The MPS allocator's own gauges: bytes handed out, bytes taken from the
driver, and the working-set maximum Metal recommends staying under. The
backstop reads the second against a mark taken from the third. All three
are zero when the backend is absent, rather than raising.
}

@defproc[(cuda-memory-info [dev device/c (cuda-device)])
         (listof (cons/c (or/c 'free 'total) exact-nonnegative-integer?))]{
The driver's free and total bytes for a CUDA device, as
@tt{torch.cuda.mem_get_info}. Free counts other processes and this
process's reserved-but-unallocated cache; total is the capacity the
high-water mark is taken from. Raises when CUDA is absent.
}

@defproc[(cuda-memory-stats [dev device/c (cuda-device)])
         (listof (cons/c (or/c 'allocated 'reserved 'peak-allocated)
                         exact-nonnegative-integer?))]{
The CUDA caching allocator's own numbers for this process: bytes allocated
now, bytes reserved from the driver, and the peak allocated.
}

@defproc[(cuda-reset-peak-stats! [dev device/c (cuda-device)]) void?]{
Resets the allocator's peak counters, as
@tt{torch.cuda.reset_peak_memory_stats}, so the next
@racket['peak-allocated] covers only what follows.
}

@defproc[(cuda-allocator-settings! [settings string?]) void?]{
Applies a @tt{PYTORCH_CUDA_ALLOC_CONF} string to the caching allocator, as
@tt{torch.cuda.memory._set_allocator_settings}:
@racket["expandable_segments:True"] lets segments grow in place instead of
fragmenting, @racket["garbage_collection_threshold:0.8"] has the allocator
return cached blocks once reserved memory passes that fraction of capacity.
Options that shape segments affect only segments created afterwards, so
call it before the first CUDA allocation. Does nothing in a build without
CUDA; raises on a string the allocator's parser rejects.
}

@defproc[(reclaim-native-memory!) void?]{
Collects and drains repeatedly, up to four rounds, while the ledger keeps
shrinking, then returns the CUDA and MPS caches to their drivers and reads
each allocator again for the charge @racket[native-memory-unaccounted]
reports, so memory a dropped graph held stops being charged at once rather
than at the next trough. For epoch boundaries and script exits; a training
loop no longer needs it.
}

@defproc[(finalizer-diagnostics)
         (listof (cons/c symbol? any/c))]{
An association list with the finalizer run and failure counts (a run is one
release of a dead tensor, by a reaper or by a drain), the captured
failure messages, the number of ledger entries, and the collections the
ledger has made: @racket['trough-collections] and @racket['trough-minors],
the full and minor collections at a trough, @racket['pressure-collections]
from the high-water backstop, and under @racket['pressure-reclaimed] the
bytes all of them released, including allocator bytes a trough's collection
freed that only the charge @racket[native-memory-unaccounted] reports had
covered.

@racket['trough-floor] is the baseline residue at a trough is measured
against, summed over the devices; @racket[native-collect-margin] is the
room allowed above it, so residue within the margin is left alone. It moves
two ways. A trough whose drain finished settles it on what the ledger still
holds, while one whose releases do not finish draining in time leaves it
where it was, so the bytes still waiting to be freed stay visible to the
next trough. Every trough also lowers it to the live size first if that is
smaller, whether or not it goes on to collect, so a floor left high by an
earlier peak cannot hide later growth.
}

@section[#:tag "intra-op-threads"]{Intra-op threads}

libtorch runs a large CPU op on a team of OpenMP threads, whose size, the
intra-op thread count, is kept per OS thread. A thread starts at the last
@racket[set-num-threads!], else @tt{MKL_NUM_THREADS}, else
@tt{OMP_NUM_THREADS}, else libtorch's default for the host. A libtorch
built with MKL caps either variable at the host's physical cores, unless
@tt{MKL_DYNAMIC} is @tt{FALSE}. Coroutine
threads share their place's OS thread's count. A @racket[dataloader] worker
runs at one.

@defproc[(num-threads) (integer-in 1 2147483647)]{
@tt{torch.get_num_threads()}: the calling OS thread's count.

@torch-examples[(num-threads)]}

@defproc[(set-num-threads! [n (integer-in 1 2147483647)]) void?]{
@tt{torch.set_num_threads(n)}. Sets the calling OS thread's count, and the
count every thread that has not yet run a parallel op starts at. Set it at
the top of a program.

@torch-examples[
(define before (num-threads))
(set-num-threads! 2)
(num-threads)
(set-num-threads! before)]}

@section{Threads and places}

Racket threads of one place share tensors, parallel threads made with
@racket[#:pool] included: they share one ledger, one set of reapers and
one collector. That sharing covers reading a tensor from several threads at
once, not writing it. An in-place mutation, @racket[copy!] or an optimizer's
@racket[step!], writes the native storage the other threads read, and
nothing in the library orders those writes, so a program that mutates a
shared tensor must synchronise its threads itself. Grad mode, autocast and
the message of a failed call are kept per OS thread: a thread made with
@racket[#:pool 'own] has its own, threads of a shared parallel pool share
their pool thread's, and coroutine threads share the main thread's
(@hyperlink["https://github.com/bkc39/rktorch/issues/194"]{#194}). The
determinism and precision switches are process-wide instead: one setting
for every thread and place (@secref["determinism"],
@secref["float32-precision"]). The intra-op thread count is kept per OS
thread (@secref["intra-op-threads"]). Two threads may
free one tensor explicitly: the handle is released once, and the other
free raises @racket[exn:fail:contract].

On Racket CS (seen on 9.1 and 9.3), a @racket[break-thread] sent to a
thread made with @racket[#:pool 'own] while it runs tensor operations can
wedge the process
(@hyperlink["https://github.com/bkc39/rktorch/issues/443"]{#443}). Stop such
a thread with @racket[kill-thread] or @racket[custodian-shutdown-all], as
@racket[dataloader] does to its workers when their custodian is shut down.

A tensor must not be sent to another place. It is accepted as a place
message but arrives as a bare pointer to the same native storage, with no
finalizer and no ledger entry, and the sending place frees that storage
when its own handle is collected.

@section{Native faults}

A native fault is a segmentation fault inside libtorch or the shim: code
reading or writing memory it does not own. Racket turns one into an
exception whose message begins @tt{invalid memory reference}, so a program
that calls a native function sees the fault as an exception it can catch,
and the library carries on.

Where no caller is waiting, a fault is taken as evidence that native memory
can no longer be trusted. That covers a reaper freeing a dead tensor, the
printer rendering one, and the library measuring a new one for the collector.
One line goes to standard error, and the native library is disabled for the
rest of the process. Every later native call raises an exception saying so,
without entering native code; the printer falls back to the tensor's shape,
and @racket[finalizer-diagnostics] keeps counting. The process stays
responsive, so work that does not need tensors can be saved before
restarting.

Disabling rather than continuing is what stops a single fault from becoming
a runaway. Before, every later free faulted too, each report re-entered
native code, and the nested messages grew until the process had to be
killed.

Set the environment variable @tt{RKTORCH_ON_NATIVE_FAULT} to @tt{exit}
before the process starts to stop at the first such fault instead: one line
on standard error, then exit status 70. Unattended jobs may prefer a clean
stop to a disabled library.

@section{Unsafe}

@defmodule[(submod torch/foreign unsafe)]

@defproc*[([(to! [t tensor?] [target (or/c device/c dtype/c)]) tensor?]
           [(to! [t tensor?] [target device/c] [dtype dtype/c]) tensor?])]{
The in-place primitive behind a layer move: rebinds @racket[t]'s storage to
the moved copy and returns @racket[t]. Every reference to @racket[t]
observes the change, which is why it lives in the unsafe submodule; a view
or detached copy made earlier is a separate tensor and keeps the old
storage, device, and dtype. The tensor's ledger
entry is re-accounted under the same handle, so @racket[native-memory-use]
reports the new device and byte count; the old storage is released by
libtorch at once when nothing else references it.
Two concurrent @racket[to!] calls on one tensor are a data race: the
ledger may go on reporting the earlier device until the tensor is next
re-accounted or freed.
}
