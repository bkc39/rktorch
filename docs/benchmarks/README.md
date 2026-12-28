# Benchmarks

`scripts/bench/` measures what a native call, an op and a training epoch
cost (#252). Results are published here as JSON lines plus a generated
summary. They are never a CI gate: CI runs only `raco test scripts/bench/`,
the harness's own tests and a smoke pass of every suite.

## Running

```bash
racket scripts/bench/run.rkt micro --out results.jsonl
racket scripts/bench/run.rkt ops --device cuda --out results.jsonl
racket scripts/bench/run.rkt e2e --cache ~/.racket/rktorch --out results.jsonl
racket scripts/bench/summary.rkt results.jsonl > results.md
```

`micro` is `crossings layers ops contracts`; `pytorch-ops`, `threads`,
`pytorch-threads`, `calls` and `host-gpu` are the L0 suites (#254), and
`scripts/bench/l0-baseline.sh` runs them all (see [L0 tables](#l0-tables));
`runtime` is `runtime-scaling runtime-native runtime-places runtime-ops`
(see [Table R](#table-r)).
Options go before or after
the suite names, and an unknown suite stops the run before anything is
measured. Records go to `--out` (appended) or standard output; a readable
line per case goes to standard error.

| option | |
|---|---|
| `--rounds N` | timed rounds; 5 by default for the micro suites, 3 for `runtime`, 1 for `e2e` |
| `--warmup N` | untimed rounds first, 1 by default, 2 for `calls` and 0 for `runtime`; `0` runs none, except in the scaling suites (`threads`, `pytorch-threads`), which always run one; ignored by `e2e`, which runs none |
| `--scale X` | multiplies the micro suites' repetitions |
| `--workers 1,4,7` | the `runtime` suites' worker counts; by default 1, 4 and 7, less those above one short of the CPUs the process may run on |
| `--trip default,64` | the `runtime` suites' collect trip settings, in MB (`collect-trip-bytes`), `default` leaving Racket's own; one row per setting |
| `--mix grain` | the op mix of `threads` and `pytorch-threads`: `small` (the default) or `grain` |
| `--device cuda` | where `ops`, `pytorch-ops`, `calls` and `host-gpu` run (`cpu`, `cuda` or `mps`); the others run on the CPU. For `e2e`, the device every child must report: a child on another fails its variant with an `error` record naming both |
| `--only 05,09` | examples for `e2e`, by prefix; `py-05` is a PyTorch twin |
| `--full` | the examples' full settings instead of the short ones |
| `--cache DIR` | one dataset cache for every example (`DIR/mnist`, ...) |
| `--variant NAME:VAR=VALUE,...` | repeat for an A/B run of `e2e`; names must differ |
| `--max-load L` | wait for a load below `L` before each group |
| `--time-limit S` | kill an `e2e` child after `S` seconds; an hour by default, twelve with `--full` |

CUDA runs need the CUDA shell, `env -u LD_LIBRARY_PATH nix develop .#cuda`.
A CPU run with one thread sets `OMP_NUM_THREADS=1`; `taskset -c` pins it.

`--max-load` samples the busy cores from `/proc/stat` over one second
(the 1-minute load average where there is no `/proc/stat`). The load
average would still count the previous example's child for a minute after
it exits.

Each `e2e` child runs in its own process group under the time limit, and
the group is killed when the child exits, so a background job it leaves
does not run into the next case; a terminal with `stty tostop` stops a
child that writes to it.

## How a case is timed

Each round runs every case of a group once, rotating their order, so two
variants alternate. A case is timed with
`current-inexact-monotonic-milliseconds` over its repetitions, after its
untimed setup: for `ops`, a collection that waits for the finalizers to
free the previous run's tensors and leaves the device's caching allocator
warm; for the other tensor cases, `reclaim-native-memory!`, which also
empties it. The record keeps
every round's per-call time and `current-gc-milliseconds` delta, their
median, quartiles and IQR, and the load average before and after.

## Suites

- **crossings** — one native call per signature class, bound with
  `get-ffi-obj` and no fault latch: `double(double,double)` from libm, a
  scalar return, a plain and a tagged pointer, a tensor struct through
  `prop:cpointer`, a `_ptr o` out-parameter, an `_s64vector`, a 4-element
  `_list`, and a `#:blocking? #t` call.
- **layers** — an 8x8 `add` with one layer of the op stack added per row:
  the `_fun` call (with an explicit free), the fault latch, the allocator
  and its finalizer, accounting and the pressure check, the OOM retry,
  shape readback, dispatch and the facade contract. `finalization` is the
  drain's cost per dead tensor; the round fails unless the timed drain
  frees every one.
- **ops** — `add` 8x8, `matmul` 64 and 512, a 3-to-16-channel `conv2d` on
  one 32x32 image, and a 64-wide `Linear` forward and backward, each through
  the facade, unchecked (the defining module's binding) and raw (the
  allocator-wrapped binding, no shape readback). On CUDA each round ends
  with an `item`.
- **contracts** — what each validation strategy costs, from AGENTS.md's
  "What the strategies cost", plus `log-mel-spectrogram` on the speech
  fixture, `--scale` calls per round. Each strategy is a submodule, so a
  `cross` loop crosses a module boundary and an `intra` loop does not. Callees come from their defining
  modules, never the contracted `torch` facade. Arguments arrive as
  parameters, since a literal lets the compiler fold an uncontracted callee
  away, and the shape loop cycles through eight tensors so the accessor is
  not hoisted out of the loop. Its `getters` group calls each short getter
  (`device`, `dtype`, `shape`, `numel`) and its `tensor-` alias on one 8x8
  tensor through the `torch` facade, so a contract that makes one name
  dearer than the other shows as a gap between the pair.
- **e2e** — the examples' runners in a child process each, with their
  `env-number` overrides. The child compiles the runner under its own
  environment before its clock starts. Every built-in optimizer's `step!`
  logs a `rktorch-step` event, and while the child listens a step on an
  accelerator waits for the device first, so the times are the device's.
  The epochs after the first are timed from the last step of each, so
  start-up, downloads, the first epoch and the closing sampling are left
  out. Steps per second are the measured steps over their span, so GC
  pauses and periodic syncs count; the median interval is kept beside it,
  and so is the median host time: from the end of one step to the host
  finishing the next, before it waits for the device.
  The first optimizer to step is the one timed, except in 15-finetune,
  where it is the last to start (the fine-tune phase).
  `loader` is a workload, not an example: `scripts/bench/workloads/loader.rkt`
  takes one tiny step per batch, so its steps per second are the loader's
  batches per second (#168). `DATASET=folder` decodes hymenoptera's training
  JPEGs in the shim and needs `--cache`; `DATASET=racket` does
  `DECODE_WORK` passes (4, about 2 ms) of pure-Racket work per sample over
  `SAMPLES` (2048). `WORKERS` (0), `PREFETCH` (2) and `BATCH` (16) set the
  loader.
  `17-workers` is `scripts/bench/workloads/workers.rkt`: example 17's
  convnet trained from a loader with `WORKERS` (0) workers and batches of
  `BATCH` (64). `VARIANT=pgm` is the chapter's pure-Racket decode (plain-PGM
  text, rotated and shifted per sample); `VARIANT=crop` is the torch
  random-crop dataset of commit `2b7ef04` (pad 2, a random 28x28 window).
  `DATASET=fixture` trains on the committed MNIST fixture instead of the
  cache.
  `cifar-loader` and `cifar-resnet` read CIFAR-10 as PNG files: the
  `ImageFolder` tree (`<split>/<class>/<n>.png`) that
  `racket scripts/bench/cifar-folder.rkt [full|fixture]` writes once from
  the archive `load-cifar10` caches (or the committed 256-image fixture)
  under `RKTORCH_CIFAR10_PNG_DIR` (`rktorch/cifar10-png` in Racket's
  `(find-system-path 'cache-dir)`, or `DIR/cifar10-png` under `--cache`),
  with a `SHA256SUMS` of its files and their `digest`. The script prints
  the digest and leaves a written tree alone; the partial directory of a
  write killed part way is removed by the next write, and one whose
  writer is still running is not. Both runners read it through `image-folder` and the loader, with
  `WORKERS` (0) workers, batches of `BATCH` (128), and `PIPELINE`:
  `per-sample` is torchvision's CIFAR augmentation in the workers
  (`random-crop` with padding 4, `random-horizontal-flip`, the float
  conversion and `normalize`, one image at a time); `batched` converts each
  image, collates, then crops, flips and normalizes the batch in the
  collate. `cifar-loader` moves each batch to the device and logs it as one
  `rktorch-step` step (the last partial batch dropped, so its images per second are its
  steps per second times `BATCH`); `cifar-resnet` trains 09's ResNet,
  optimizer and schedule from the loader (`BASE`, 64). `DATASET=fixture`
  reads the fixture tree; `PNG_DIGEST` refuses a tree whose digest does not
  start with it.
  `librispeech-loader` is the audio arm: LibriSpeech dev-clean, read by
  `(librispeech-utterances "dev-clean" #:root root)` (the twin by
  torchaudio's `LIBRISPEECH(root, url="dev-clean")`), `root` being
  `RKTORCH_LIBRISPEECH_ROOT` (the directory holding `LibriSpeech/dev-clean`),
  else where `(librispeech-root "dev-clean")` extracts
  it, `<audio cache>/librispeech/dev-clean`; under `--cache` it is
  `DIR/audio/librispeech/dev-clean`. Fetch it once with
  `RKTORCH_AUDIO_DIR=DIR/audio racket -l racket/base -l torch/audio/librispeech -e '(librispeech-root "dev-clean")'`
  (without `RKTORCH_AUDIO_DIR` for the default cache); a run without it
  refuses rather than downloading, printing that command, or, for a root
  not ending in `librispeech/dev-clean`, where to put the corpus. Each utterance is decoded and turned
  into 80 log-mel frames (example 07's front end) in the `WORKERS` (0)
  workers, the default collate zero-pads each batch of `BATCH` (16) to its
  longest, and each batch is moved to the device and logged as one step.
  Utterances come in id order (code point order, as torchaudio sorts),
  unshuffled, the last partial batch dropped, so both sides build the same
  batches; `SAMPLES` takes the first that many. `py-librispeech-loader` is `DataLoader(num_workers=WORKERS)` over
  the same utterances, `torchaudio.load` (FFmpeg through torchcodec, where
  rktorch decodes with libsndfile), the same log-mel in torch, and
  `pad_sequence` in the collate (pinned and `non_blocking` on CUDA; `meta`
  records `pin_memory`, `utterances` and the first batch). The loader
  comparison runs both at `WORKERS` 0, 2 and 4:
  `racket scripts/bench/run.rkt e2e --only librispeech,py-librispeech
  --variant w0:WORKERS=0 --variant w2:WORKERS=2 --variant w4:WORKERS=4`.
  `py-05-mnist`, `py-09-resnet` and `py-17-workers` are PyTorch twins in
  `scripts/bench/python/`, run by `python3` in place of `racket` and timed
  the same way: they write the steps file the `rktorch-step` listener
  writes, synchronizing the device before each step, and their GC times are
  CPython's collector pauses (`gc.callbacks`). Each twin keeps the
  example's model, batch, optimizer algorithm and hyperparameters, schedule
  and augmentation: device-resident
  data batched from a CPU `randperm` like rktorch's loader over a tensor
  dataset, `cudnn.benchmark` off, the loss read every step where the example
  reads it; 09's twin crops and flips each image as `random-crop` and
  `random-horizontal-flip` do, under `bf16` autocast on CUDA, with
  `OneCycleLR(cycle_momentum=False)` for `one-cycle-lr`; since #391 the
  example also validates under `bf16`, its twin does not. They read the
  rktorch dataset caches (`RKTORCH_MNIST_DIR`, `RKTORCH_CIFAR10_DIR`, or
  under `--cache`), and take `DATASET=fixture`, `BATCH` and (09) `BASE`.
  `py-17-workers` is `DataLoader(num_workers=WORKERS)` over the same two
  datasets, its PGM decode and jitter in pure Python.
  `py-cifar-loader` and `py-cifar-resnet` are
  `DataLoader(num_workers=WORKERS, pin_memory=True)` over torchvision's
  `ImageFolder` on the same tree (pinned only on CUDA, with
  `non_blocking` copies; their `meta` records `pin_memory` and the tree's
  `fixture_digest`). `PIPELINE=per-sample` is torchvision's
  `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `ToTensor` and
  `Normalize` per image in the workers; `PIPELINE=batched` collates the
  `ToTensor`'d images and crops and flips the batch in the collate, image
  by image as 09's twin's `random_crop` does, where rktorch's `random-crop`
  gathers the batch at once; then it normalizes the batch. They have no
  `-per-param` form.
  The twins' optimizers are PyTorch's defaults: on CUDA `Adam` and `SGD`
  pick the `foreach` kernels, one launch per op over every parameter, and
  `zero_grad()` drops the gradients (`set_to_none=True`), as `zero-grads!`
  does. rktorch's optimizers step each parameter alone, so each twin has a
  `-per-param` form (`py-05-mnist-per-param`, ...) that runs with
  `OPTIMIZER=per-param`: `foreach=False`. Both record `optimizer` and
  `foreach` (as PyTorch resolved it) in their `meta`.
  Every step is settled before it is logged. A twin calls
  `torch.cuda.synchronize()`, one call; rktorch's `settle!` reads one
  element of a parameter (`flatten`, `select`, `item`: three accounted ops
  and a device-to-host copy, since rktorch binds no stream sync), so each
  rktorch step carries a few µs of host work and a 4-byte copy the twin's
  does not.
  The recorder child reads `RKTORCH_BENCH_COLLECT_AT_TROUGHS` (`0` or `1`)
  and `RKTORCH_BENCH_COLLECT_BUDGET` (a share in (0, 1]) and runs the
  example under `native-collect-at-troughs` and `native-collect-budget` set
  to them, so a variant can sweep the GC policy. The budget is read only
  at troughs, so a budget with `RKTORCH_BENCH_COLLECT_AT_TROUGHS=0` is
  refused. A child sees these two only as its variant sets them, never from
  the caller's environment. A `torch` without
  `torch/foreign/raw/pressure-settings.rkt` runs with its own collection
  defaults, and a variant that sets either variable against it is refused.
- **pytorch-ops** — `ops`'s cases in PyTorch (`scripts/bench/python/ops.py`),
  same shapes and repetitions, eager, `variant` `pytorch`, with
  `torch.set_num_threads` set to rktorch's `at::get_num_threads`. On CUDA
  each round ends with `torch.cuda.synchronize()`. `ops` and `pytorch-ops`
  both include `matmul-2048` and a batch-128 `conv2d`. Neither side empties
  the caching allocator between runs, so both time an op on a warm cache,
  as a training loop runs it: PyTorch frees a result when its last
  reference goes, and `ops` collects and drains before every run, so each
  run starts with the previous run's blocks back in the cache. Emptying it
  instead (what `reclaim-native-memory!` does) would make every rktorch run
  pay fresh device allocations the twin's does not.
- **threads** — the ops per second of a fixed CPU op mix (an 8x8 add, a
  64-wide matmul, a relu and a sum) on 1, 2, 4 and 8 `(thread thunk #:pool
  'own)` threads, for `--scale` × 2 s a round, while the main thread is
  `idle` (blocked in `sync`) or `train`s a small MLP (784-256-10, SGD,
  batch 64), whose steps per second are kept as `main_steps_per_s`. The
  workers start, wait at a flag, and the clock starts as it releases them.
  Each worker counts every mix it finishes, and the ops are those counted
  when the main loop ends. Every worker runs its mix at least once, even
  when the run ends before it is first scheduled, so a mix that raises
  always fails the run. A round is at least 0.5 s and the scaling suites
  always run at least one warmup round, a smoke run included. The workers stop at a flag, set even when the main
  loop raises, and are killed after a grace period, never shut down with
  their custodian (racket/racket#5614); `stopped` counts those that
  stopped in time. A worker that raises stops the others, and the run
  raises it, so the case fails rather than reporting fewer ops. Warmup
  runs are not kept. `--mix grain` runs a mix above ATen's grain size
  (`at::internal::GRAIN_SIZE`, 32768 elements) instead, a 256×256 matmul
  and a 256×256 add, so each worker's ops start an OpenMP team of
  `OMP_NUM_THREADS` threads, or of MKL's thread count where that is lower
  (ATen sizes each thread's team by `mkl_get_max_threads`). The small mix's elementwise ops stay below
  it, but its 64×64 matmul goes to MKL, which starts a team of its own, so
  above one intra-op thread the small mix peaks with the grain mix. The
  grain mix builds its tensors on its worker's first call, so the main
  thread starts no team for it. A process's first run starts the
  collector's sweeper threads, which Chez starts lazily and keeps, with
  a collection over 32 allocating threads, so no run's peak counts one it
  started. A run first waits (up to 2 s) for the process's OS
  thread count to stop falling, since the last run's workers and their
  teams take a moment to exit, and records it as `baseline_os_threads`. A
  green thread on the main pool then counts the entries of
  `/proc/self/task` every 100 ms of the run, and the row keeps the most it
  saw over its rounds as `peak_os_threads` (both null without `/proc`, as
  on macOS): a team per worker shows as a peak that grows with workers ×
  intra-op threads. The
  Racket process holds more OS threads of its own than Python's at one
  worker, so read a side's peak down its column, not across the two.
- **pytorch-threads** — the same mix and main loop in PyTorch, on
  `threading.Thread`s, with `torch.set_num_threads` at rktorch's thread
  count, released and counted the same way, and failing the same way. Its
  main loop drops the gradients (`zero_grad()`), as `zero-grads!` does.
  It takes the same `--mix` and records the same baseline, and its
  `peak_os_threads` counts its sampler, a Python thread, as one of them.
- **calls** — native crossings per training step of 05 and 09 by phase
  (`data`, `zero-grads`, `forward`, `backward`, `optimizer`, and 09's
  `loss-item`) and in all (`step`, counted whole), on synthetic
  device-resident data (`scripts/bench/workloads/phases.rkt`), with the
  default device set outside the count, as the examples set it once per
  run. Every binding enters the fault latch, where `with-crossing-hook`
  counts the crossings. The `ledger-entry-added` race point counts the
  accounted tensors, every output of a multi-output op included, and
  `free-released`, `finalizer-releasing` and `generator-releasing` count
  the frees. Accounting a tensor reads its size and device (two
  crossings), so a phase's op calls are its crossings less its frees and
  twice its accounted tensors; a tensor whose size or device cannot be
  read costs its two crossings uncounted. A batched gradient fetch (`with-gradients`) reports every
  size and device in its one crossing, so `ledger-entry-added/batched`
  takes each of its tensors back out of the count, and a batched free
  (`frees-released/batched`) of N handles counts as one free. Counting
  runs with `native-collect-at-troughs` off, so no
  trough collection lands in `backward`; each counted step follows
  `reclaim-native-memory!`, so frees of an earlier step's tensors land
  outside it, and a free the finalizer thread makes lands in whichever
  phase is running.
  The crossing hook runs inside every native call, the finalizer thread's
  included, so a hook must not raise, must not call native code, and must
  tolerate being called from another thread; the bench's counters are
  `box-cas!` loops.
- **host-gpu** — 09's step on `--device`, timed per phase by the host clock
  without a sync and whole with a sync at either end: `item` reads the loss
  every step as the example does, `no-item` skips it, `phase-sync` settles
  after every phase. An unsynced phase time is not the host's own: once
  the launch queue is full the host waits on the device inside the next
  launch, so near the balance of host and device a step times about the
  same either way. A synced phase time includes `settle!`'s own cost and
  whatever the device had queued. The host's own time comes from a proxy
  instead: the same step at `#:base 4` (variant `proxy`) and the same
  batch, so the same ops and the same per-image crops, with almost no
  device work. Its step time is the host's time at the real op count; the
  `item` mode's `loss-item` wait is the device's excess over the host.
  Every step record also keeps `gc_ms`, the `current-gc-milliseconds`
  spent in its steps, per step: the proxy's smaller activations trigger
  fewer byte-driven collections than the real step, so the step less the
  proxy is device time only net of GC.
  CUDA events or `nsys` would separate the two directly; neither is bound
  or in `.#cuda`. Each warmup round runs the step and the proxy once,
  untimed; with `--warmup 0`, as in a smoke run, none runs, so the first
  round's first mode pays the first-call costs (cuDNN, the caching
  allocator's growth).
- **runtime-scaling** — pure Racket, no rktorch: k `#:pool 'own` threads
  each run a fixed amount of one workload, and the row times them from
  release to the last finishing (`wall_ms`). The workloads: `cpu`, a
  fixnum loop that allocates nothing (the CPU floor); `alloc`, short-lived
  8-element vectors; `alloc-retain`, the same vectors kept in a 20,000-slot
  ring, as prefetched batches are; `alloc-guarded`, each vector registered
  with a Chez guardian, drained every 1024; `sema`, a Racket semaphore's
  post and wait; `os-sema`, an OS semaphore's; `cas`, a `box-cas!`
  increment. Main is `idle` (waiting on the workers) or `alloc`ates
  vectors until they finish, keeping its rate and its pauses. `--scale`
  multiplies each workload's units.
- **runtime-native** — k threads loop on libc `usleep` (2000 or 200 µs)
  while main allocates for `--scale` × 3 s (at least 0.5 s). A `plain`
  call is an ordinary foreign call, `collect-safe` is the same call bound
  `#:blocking? #t`, and `poll` follows the plain call with
  `disable-interrupts` and `enable-interrupts` (`ffi/unsafe/vm`), which
  joins a pending collection at once; `between` is `alloc` when the worker
  allocates a vector after each call. A `none` row runs no worker. Main
  reads the clock every 4096 allocations; the gaps between reads are its
  pauses (p50, p99, max). Workers are released and stopped as `threads`'s
  are.
- **runtime-places** — `alloc-retain` in k places against k threads, main
  idle, timing the work phase only: every place is started and has its
  units before the clock starts. The place worker is `place-worker` in
  `scripts/bench/runtime-work.rkt`, found by its path, not the working
  directory; a place that fails reports its error rather than leaving main
  waiting.
- **runtime-ops** — the real shim ops at the raw layer (`tr-add/raw` on
  32×32, `tr-matmul/raw` on 256×256 and 1024×1024, through
  `tensor-allocator`) in k workers, `plain`, `poll`, or `collect-safe`
  (the same C symbol rebound `#:blocking? #t` with `define-torch`), while
  main allocates or trains `threads`'s MLP; a `none` row per main runs no
  worker. Rows keep main's rate (M allocs/s or steps/s), its pauses (for a
  training main, its step times), the workers' ops per second and µs per
  op per worker.

| example | short | full | timed |
|---|---|---|---|
| 05-mnist | `EPOCHS=3` | `EPOCHS=3` | epochs 2-3 |
| 06-gpt | `STEPS=300` | `STEPS=2000` | steps after 50 |
| 08-diffusion | `EPOCHS=2` | `EPOCHS=10` | epochs after the first |
| 09-resnet | `EPOCHS=3` | `EPOCHS=30` | epochs after the first |
| 10-dcgan | `EPOCHS=3` | `EPOCHS=5` | the discriminator's steps |
| 11-vae | `EPOCHS=3` | `EPOCHS=10` | epochs after the first |
| 12-char-rnn | `EPOCHS=3` | `EPOCHS=30` | epochs after the first |
| 13-translation | `EPOCHS=3` | `EPOCHS=30` | epochs after the first |
| 15-finetune | `FINETUNE_EPOCHS=3` | `FINETUNE_EPOCHS=15` | the fine-tune phase (`FEATURE_EPOCHS=0`) |
| 16-style-transfer | `STEPS=100` | `STEPS=1000` | steps after 20 |
| 18-vit | `EPOCHS=3` | `EPOCHS=30` | epochs after the first |

An A/B run alternates its variants every round, and each variant is a set
of environment variables; `PLTUSERHOME=<checkout>/.racket-user` runs the
other checkout's `torch`. The recorder loads only what that `torch` has: a
checkout without `torch/foreign/raw/native-location.rkt` has its shim read from
its `native-libs/`. A checkout older than the `rktorch-step` event
(its `torch` has neither `torch/private/step-log.rkt` nor its compiled `.zo`) logs no steps, so a child of
such a checkout that completes is timed whole, from the end of its compile
to its exit (`timing` `wall`, no `error`). A workload that logs its own
`rktorch-step` events (`cifar-loader` and `librispeech-loader`, via `log-batch!` in
`scripts/bench/workloads/batch-log.rkt`) is timed by those steps on any checkout. A child whose `torch` has the
hook, or that does not name its `torch`, and logs no steps is an `error`,
never a whole-run time. So is a child that exits non-zero, even after
logging every step, and one still running after its time limit, which is
killed with its process group. When any
run of an example is timed whole, every variant's summary for it uses the
whole-run times (`timing` `wall`, unit `s/run`), so the ratio compares like
with like; otherwise `timing` is `steps`. Relative paths in `PLTUSERHOME`, `PLTADDONDIR`
and the `RKTORCH_*_DIR` cache variables are taken from the working
directory. The summary compares each variant with the first by
`paired-ratio`: the median of the per-round time ratios (below 1 is
faster) with a sign-test interval, which needs 6 rounds to reach 95%.

## L0 tables

`scripts/bench/summary.rkt` adds a table for each L0 measurement it finds:

- **A. Per op against PyTorch** — `ops` facade and raw beside
  `pytorch-ops`, in µs per call, and their ratios, one table per device and
  thread count and invocation (`run_id`).
- **B. Thread scaling** — ops per second at each worker count, each
  implementation's ops over its own idle-main one-thread ops, rktorch over
  PyTorch, the main thread's steps per second, and each side's peak OS
  threads, one table per intra-op thread count and invocation (`run_id`).
  Each row names its mix and intra-op thread count, so the tables of the
  `OMP_NUM_THREADS` passes read as an intra-op × workers grid; a row
  recorded before the mix and the peak existed shows `small` and `-`. An
  idle row's ratio is
  the speedup over one thread. A train row measures how far a training
  main slows the workers: rktorch's workers run their ops on their own OS
  threads, sharing only the collector with main, PyTorch's wait on the GIL.
- **C. Loader end to end against PyTorch** — `17-workers` beside
  `py-17-workers` and `py-17-workers-per-param`, per variant, as D.
- **D. Training against PyTorch** — `05-mnist` and `09-resnet` beside their
  twins: the e2e median and the median step interval (`step_ms`) of each,
  rktorch over PyTorch's default optimizer and over its per-parameter one.
  A pair given a setting that one side reads and the other does not (the
  records' `reads`) gets no ratios, and the row names those settings; so
  does a twin timed in another `timing` or `unit` (a whole-run `s/run`
  against `s/epoch`), named as `PyTorch-unit=` or `per-param-unit=`. C and D
  pair only within one invocation (`run_id`).
- **E. Native calls per step** — the `calls` records: crossings, frees,
  accounted tensors and op calls.
- **F. Host and device time per step** — the `host-gpu` records: each
  phase's unsynced and synced time, their sum without `loss-item`, the
  synced step, the GC time in each step and the step net of it, the host
  proxy raw and net of GC and its share of the step either way, and the
  `loss-item` wait. Times are the host's wall clock; GC counts whole
  milliseconds a round.
- **G. GC per epoch** — every rktorch e2e summary's median `epoch_gc_ms`,
  steps per second, and GC's share of the epoch, H's rows left out.
- **H. CIFAR-10 and LibriSpeech loaders against PyTorch's DataLoader** —
  `cifar-loader` (images per second), `librispeech-loader` (utterances per
  second, both its steps per second times `BATCH`) and `cifar-resnet`
  (seconds per epoch) beside their twins, per pipeline and worker count, one row for every variant either
  side ran: the device, rktorch over PyTorch in time, the row's noise
  floor (the wider of its two spreads), each side's steps per second, its
  median host time per step (`host ms/step`, before the device settles)
  and its median settled step interval (`settled ms/step`), GC per epoch
  and its share, and the spread (IQR over median) of each side's rounds;
  a spread, and so a floor, needs 3 rounds. PyTorch's GC columns count
  Python's cyclic collector in the main process only, not its workers and
  not reference-count frees. The notes mark a row `no twin` when one side
  has no summary, `device X≠Y` when the two ran on different devices and
  `timing U (T)≠U′ (T′)` when they were timed differently, a wall-timed
  run beside an epoch-timed one (neither gets a ratio, and the second
  leaves the unit `-`), `pin_memory (PyTorch only)` when the twin pinned
  its batches (rktorch has no pinned memory, #307), `twin crops per image`
  on the `batched` rows, and `load L ≥ M` when a run of the pair ended
  with the one-minute load at or above `--max-load`. Its heading is the
  host, `OMP_NUM_THREADS` and run, not the device, so a split pair stays
  in one table; the CIFAR loader rows, the LibriSpeech rows and the ResNet
  rows are separate invocations, so separate tables.

`scripts/bench/l0-baseline.sh` (unsets `OMP_NUM_THREADS` and
`MKL_NUM_THREADS`) takes the baseline from the host shell, entering one dev
shell at a time: in `nix develop`, A on the CPU at the default thread count
and at `OMP_NUM_THREADS=1`, and B at one ATen thread on the small mix and
at `OMP_NUM_THREADS` 1, 4 and 8 on the grain mix, one invocation each;
in `env -u LD_LIBRARY_PATH nix develop .#cuda`, A, E and F on CUDA, C over
`VARIANT` `pgm`/`crop` × `WORKERS` 0/2/4, D at the short settings, and G
(05 and 09) with troughs off, then on at collect budgets 0.01, 0.05 (the
default), 0.2 and 1; then, in the same shell, the `loader` stage writes
the CIFAR-10 PNG tree under `BASELINE_CACHE` and runs H with
`--device cuda`: `cifar-loader` at `WORKERS` 0, 1, 2, 4 and 8 and
`cifar-resnet` at 0, 2 and 4, each `PIPELINE` `per-sample` and `batched`,
beside their twins, with `PNG_DIGEST` set to the tree's. C and H run at
`OMP_NUM_THREADS=1`, both sides: each rktorch worker on its own OS thread
(`#:pool 'own`) would otherwise start its own OpenMP team, where
PyTorch's DataLoader workers call `torch.set_num_threads(1)` (#533). C
and H baselines taken before this ran at the default and are not
comparable. Every other stage runs at libtorch's default thread count
unless a pass or variant sets one. An
example and its twins run as one group, whose
order rotates every round as the micro suites' cases do, so drift reaches
both sides of a ratio alike. Each group waits for a load below 4; the
records go to `baseline-<date>.jsonl` in `BASELINE_DIR`
(`${XDG_DATA_HOME:-~/.local/share}/rktorch/bench`, outside the repository)
and the summary beside it.

```bash
scripts/bench/l0-baseline.sh         # all: cpu, cuda, summary
scripts/bench/l0-baseline.sh cpu     # one stage: cpu, cuda, loader or summary
BASELINE_SMOKE=1 scripts/bench/l0-baseline.sh
```

`BASELINE_ROUNDS` sets every suite's rounds (unset, e2e runs 3 and the
others their own defaults); `BASELINE_MAX_LOAD` (4), `BASELINE_CACHE`
(`~/.racket/rktorch`), `BASELINE_DATE`, `BASELINE_DIR` and `BASELINE_OUT`
(the path without its extension) change the defaults. The full run starts
the JSONL afresh; a single stage appends to it. `BASELINE_SMOKE=1` writes
`smoke-<date>` and runs every step at the smallest settings both sides of
a pair read: the loader on the MNIST fixture, 05 and 09 on the cached datasets at
`EPOCHS=2` (their rktorch runners read nothing else), G at one budget, and
H on the fixture's PNG tree at `WORKERS` 0 and 2, `cifar-resnet` at
`BASE=4`.

## Table R

Table R isolates the Racket runtime from rktorch: what k parallel threads
cost each other through the collector, and what a foreign call in one
thread costs a thread that allocates. Table B mixes native ops, the
ledger and GC; R1-R3 have no native op at all, and R4 has the shim op and
nothing above the raw layer.

- **R1. Pure-Racket scaling** — each workload's wall time at k over its
  time at the lowest k (`÷ k=1`; 1.00 is perfect scaling, since each
  worker does a fixed amount), beside the `cpu` workload's at the same k,
  main mode and trip: the CPU floor, what the host's cores give a loop
  that never allocates. A workload's excess over its floor is the
  runtime's share. `GC ms` is the collector's time over the run, and
  `main M allocs/s` main's rate when it allocates.
- **R2. Native calls beside an allocating main** — main's allocation rate,
  over the `none` row's, and its pauses, per call, `between` and mode.
- **R3. Places against threads** — the same rows side by side, each over
  its own lowest k, with each run's GC time; Racket CS counts every
  place's collections in it, not the main place's alone.
- **R4. Real ops in workers** — main's rate over its `none` row's, its
  pauses, and the workers' throughput, per op, mode and main.

Every row names its trip setting, and the heading the host, its CPU list,
`OMP_NUM_THREADS`, how many CPUs the process may use (`affinity_cpus`) of
the host's, and the run. `spread` is the IQR over the median of the
row's rounds, and needs 3; identical cells on the lab host vary by ±15%,
so read ratios, not absolutes, and repeat a run before trusting a gap
inside its spread. Each round measures the load from outside the suite:
the host's busy cores over the round less the suite's own CPU time
(`/proc/stat` less `/proc/self/stat`, so its k workers and main do not
count), or, without `/proc`, the 1-minute load less k + 1. A row whose
outside load reached `--max-load` in any round is noted `load L ≥ M`.

On a hyperthreaded host, two threads on one core's siblings share its
execution units, and the CPU floor itself stops scaling past the
physical cores. Run under `taskset` over one hyperthread per physical
core (`/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` names
each CPU's siblings; on the lab's i9-9900K, CPUs 0-7 are one per core), with
k at most cores − 1, so main has a core of its own; the default
`--workers` stops one short of the CPUs `taskset` leaves. Under
`OMP_NUM_THREADS=1`, as R4 needs, no op starts a team.

```bash
OMP_NUM_THREADS=1 taskset -c 0-7 racket scripts/bench/run.rkt runtime \
  --max-load 4 --rounds 3 --out runtime.jsonl
```

What it reproduces, each figure on the Racket that measured it:

- retained allocation gets no parallel speedup: `alloc-retain` runs
  7-9× slower at k = 7 than at k = 1, against a CPU floor of about 2×,
  and summed GC time grows from 0.1-0.2 s to 8-13 s (Racket 9.3; #532,
  E1);
- on Racket 9.3, one worker in a plain 2 ms foreign call stalls an
  allocating main for hundreds of milliseconds at a time, about 150
  calls (main's p99 pause 494-500 ms), and a collect-safe call removes
  the stall (0.09-0.10 ms) (#532, E2; the mechanism in #538). On Racket
  9.1 the same plain call holds a collection off for about one call
  (p99 0.91-0.97 ms; collect-safe 0.11-0.12 ms), so the stall is a 9.2+
  effect (#551);
- places share the collector, so `alloc-retain` slows in k places about
  as it does in k threads (Racket 9.3; #532, E5);
- on real ops, long native calls hurt: 1024² matmuls in plain calls cut a
  training main's rate several-fold at k = 7, collect-safe calls do not,
  and the poll only bounds the pause to one call; small ops lose the same
  in every mode, so that loss is allocation and GC, not the FFI (Racket
  9.3; #538, and the recommendation in #263).

## Records

One JSON object per line: `suite` (`micro`, `e2e`, `scaling`, `calls`,
`host-gpu`), `impl` (`rktorch` or `pytorch`), `group`, `case`,
`variant`, `unit`, `reps`, `samples` (one per round), `gc_ms`, `stats`
(`median` `q1` `q3` `iqr` `min` `max` `n`), `load` and `load_end` (1, 5
and 15-minute averages), and `meta`: `git_sha`, `git_dirty`, `racket`,
`libtorch`, `device`, `gpu` (the selected CUDA device's name, null unless
`CUDA_VISIBLE_DEVICES` names it by a unique UUID prefix, or by index under
`CUDA_DEVICE_ORDER=PCI_BUS_ID` or on a host whose GPUs are all one model), `threads`
and where that came from (`at::get_num_threads`, else `MKL_NUM_THREADS`,
`OMP_NUM_THREADS` or the core count), `omp_num_threads` and
`mkl_num_threads` as set, `cores`, `cpu`, `affinity` and its count
`affinity_cpus` (null without `/proc`), `host`, `os`; `run_id` is shared by every record one
`scripts/bench/run.rkt` invocation writes, and the summary pairs A/B ratios only within
one. The summary gives each micro invocation its own section, headed by its
commit, host, execution (device, threads and their source, GPU) and run id,
so appended runs never merge. `e2e` sections are per host (name, CPU, OS,
affinity) with the execution per row, so an A/B over `OMP_NUM_THREADS` or
the device still yields its ratio. An `e2e` run also writes one `run` record
per child: `steps`, `steps_per_epoch`, `epoch_s`, `epoch_gc_ms`, `step_ms`,
`host_ms` (absent for a child that logs no host stamp), `steps_per_s`, `steps_per_s_median`, `wall_s`, `timing`, `exit_code`, `settings`
(the summary shows them without the `RKTORCH_*_DIR` caches); its `summary`
record adds each run's mean `epoch_gc_ms`, median `step_ms` and
`host_ms`, its one-minute load (`run_loads`), the `--max-load` it ran
under (`max_load`), and `reads`, the settings its runner reads. A twin's `meta` is the parent's
with the child's `impl`, `python`, `libtorch` (the torch version),
`device`, `threads` (`torch.get_num_threads`), `omp_num_threads` and
`mkl_num_threads` as the child saw them (null when unset, which H reads
as rktorch's false) and, for the e2e twins,
`optimizer` and `foreach` over it; torch's name for the GPU
goes to `torch_gpu`, so `gpu` stays the parent's and a twin pairs with the
rktorch records of its device. `scaling` records add `threads_run`,
`main_steps_per_s` and `stopped` (one per round), `settings` (`seconds`
per round, `warmup` rounds), `mix` (`small` or `grain`) and
`peak_os_threads` and `baseline_os_threads` (the most over its rounds,
null without `/proc`); `runtime` records (`group` `scaling`, `native`,
`places` or `ops`) add the row's `workload`, `k`, `main`, `trip_mb`
(`default` or MB), `ffi` (`none`, `plain`, `poll` or `collect-safe`),
`between`, `runner` (`threads` or `places`), `units` or `seconds`,
`max_load`, and per round `wall_ms`, `work_gc_ms`, `main_rate`,
`pause_p50_ms`, `pause_p99_ms`, `pause_max_ms`, `worker_ops_per_s`,
`us_per_op`, `stopped` and `load_outside` (the busy cores outside the
suite over the run, as Table R notes it); `host-gpu` step records add `gc_ms` per step,
one per round; `calls` records count
crossings in `samples`, frees in `frees` and `free_stats`, accounted
tensors in `tensors` and `tensor_stats`, and op calls in `op_calls` and
`op_call_stats`. An
`e2e` record's `meta` comes from the child that ran it, so an A/B across
checkouts records each one's commit, and the summary shows it per row.
A child sees none of the caller's example variables (`EPOCHS`, `STEPS`,
`EXCERPT`, `OUT`, ... as its runner reads them) except those its settings
give. A failed example writes an `error` record (`case`, `variant`,
`exit_code`, `error`, and `meta_from`: `child`, or `parent` when the child
died before recording its own), listed under Failures in the summary with
its commit and execution. A failed child is not run again; the rest of
its group (the example's other variants and its twins) runs every round,
and the completed runs still get their summaries.

## Baseline

Results are not committed. A leg's review packet carries its tables, and
it compares against its base by running both checkouts in one run (see
`PLTUSERHOME` above) rather than against stored records. The L0 tables are
on #380.

## Per-op cost scoreboard (#255)

`scripts/bench/op-cost.rkt` prices rktorch's fixed per-op cost against
PyTorch, and is the before/after table every #255 leg reports:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nix develop -c \
  taskset -c 0-8 racket scripts/bench/op-cost.rkt --reps 5
racket scripts/bench/op-cost.rkt --summarize op-cost-<stamp>.jsonl
```

It writes `op-cost-<stamp>.jsonl` and `op-cost-<stamp>.md` to `--out-dir`
(default `BASELINE_DIR`, else `~/.local/share/rktorch/bench`), refuses a
directory inside the repository, a records file that already exists (one
file is one run; a reused `BASELINE_DATE` needs a new value), and more than
one ATen intra-op thread. `taskset` is optional; the meta row records the affinity. Pin
n+1 CPUs for n threads or workers: main and the reapers run beside them. The
driver warns on stderr when the affinity mask (`Cpus_allowed_list`) has n
or fewer, or, without one, when `nproc` (else `sysctl -n hw.ncpu`) counts n
or fewer CPUs available. `--smoke` takes the smallest settings (one rep, one
64-sample epoch) and keeps the pipelines' warm-up epoch; flags after it
override it.

- **Ops:** scalar add (`(+ (zeros 1) 1.0)`), 8×8 add, `zeros 8 8`,
  `narrow`, `stack` of 32 random 3×32×32 tensors, and one cifar sample
  through `scripts/bench/workloads/pipelines.rkt`'s augmentation (44
  tensors; K4 divides its heap bytes by them).
- **Conditions:** the main thread, then 1/2/4/8 `#:pool 'own` threads
  running the same loop (`--threads`), `--reps` interleaved repetitions,
  PyTorch's rep between rktorch's. Each worker builds its own case, with
  its own generator. Each row records µs/op per thread, ops/s summed,
  Racket heap bytes per op, finalizer runs, GC ms and the load average. A
  threaded row's µs/op adds main's OS-thread CPU time, where the
  finalizers run while main waits (Linux; `thread_us_per_op` leaves it
  out), and the fraction of the ops finalized inside the window: what
  runs after it is not priced.
- **Attribution:** a ladder of layers, each adding one piece of the
  op path, built in the bench from the library's own wrappers (no library
  switch): `raw` (the C call and an explicit free), `registered`
  (`registering`), `retry` (`oom-retry`), `accounted` (`account!`),
  `checked` (`tensor-allocator`, so the pressure check), `wrapped` (shape
  readback), `unchecked`, `facade`. Every layer that registers yields to
  the finalizer thread after the op, as the pressure check does, so
  finalization lands in the registration piece. `stack` leaves out
  `registered` and `retry`, which would hold 393 KB per op with no
  phantom bytes. A piece is the median of its paired per-rep step; the
  steps telescope to the top layer, so their sum against its median is
  reported as median noise only. The independent check is leave-one-out:
  `wrapped` against `wrapped` without the retry, the accounting or the
  pressure check, flagged when it differs from the ladder's piece by more
  than 10% of `wrapped`. The sampler (`profile-lib`) samples the facades
  and the contracted add; crossings per op come from the crossing hook,
  finalizers' frees included.
- **Pipelines (K5, K6):** `--suites pipelines` runs the jpeg, cifar and
  text loaders of `scripts/bench/workloads/pipelines.rkt` against
  `scripts/bench/python/pipelines.py` at `--pipeline-workers` (default 0
  and 8), one child process per cell. The jpeg twin crops uint8 before
  converting; rktorch converts first (#458).
  `--samples`, `--warmup` and `--epochs` shorten them. PyTorch's persistent
  workers start inside the first epoch, so K5 at w > 0 reads n/a for a cell
  timed without a warm-up epoch. Records written before #505 carry no
  `warmup` field, so K5 on an old `--warmup 0` smoke run still shows the
  inflated ratio. K6 is GC CPU µs per sample at each worker
  count: `current-gc-milliseconds` sums GC CPU over OS threads, so it is no
  share of wall time.

The summary's K1–K6 table follows the #255 metrics comment. K1 and K2 set
process CPU per op (every OS thread, the reapers included) beside wall time,
n/a for records written before it was recorded.

## M0: the gap budget (#555)

`scripts/bench/m0.rkt` re-measures the loader and multi-worker gap to
PyTorch, and is the scoreboard every #555 leg reports against. It runs
under one Racket at a time, so a full M0 is two runs, on 9.3 and on 9.1,
summarized together:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RKTORCH_CIFAR10_PNG_DIR=~/.racket/rktorch/cifar10-png
export RKTORCH_HYMENOPTERA_DIR=~/.racket/rktorch/hymenoptera
export BASELINE_DIR=~/.local/share/rktorch/bench
nix develop -c taskset -c 0-8 racket scripts/bench/m0.rkt --racket 9.3 --rounds 5
racket scripts/bench/m0.rkt m0-9.3-<stamp>.jsonl m0-9.1-<stamp>.jsonl > m0.md
```

It writes `m0-<racket>-<stamp>.jsonl` and `.md` to `--out-dir`
(default `BASELINE_DIR`, as `scripts/bench/op-cost.rkt`; in the dev
shell Racket's home is `PLTUSERHOME`, inside the checkout, so set one),
and refuses a directory inside the repository, an existing records file,
more than one ATen thread and a Racket other than `--racket`. `--smoke`
runs one round of the smallest arms on the PNG fixture.

- **Cells.** Loaders at `--workers` (0, 1, 2, 4, 7) over five
  pipelines: `cifar-png` (the CIFAR-10 PNG tree per sample, with the
  augmentation of `scripts/bench/workloads/cifar-pipeline.rkt`),
  `cifar-batched` (the same tree, augmented per batch), `jpeg`
  (Hymenoptera, the K5 jpeg pipeline of
  `scripts/bench/workloads/pipelines.rkt`), and K5's `cifar` and `text`;
  and #439's training arm, main's steps per second while
  `scripts/bench/threads.rkt`'s workers run, at `--train-workers` (1, 2,
  4, 8). Each epoch is `--samples` long (by default 2048, 4096, 512,
  4096 and 4096); a PNG epoch takes every (n ÷ samples)-th image of the
  tree, both sides alike.
- **Arms.** Every arm is its own child process at `OMP_NUM_THREADS=1`
  and `MKL_NUM_THREADS=1`: rktorch's `dataloader`
  (`scripts/bench/m0-cells.rkt`), PyTorch's `DataLoader` with
  `persistent_workers=False` (`py`, like for like, since rktorch starts
  its workers per traversal, #536) and, at w > 0, with
  `persistent_workers=True` (`py persistent`, the K5 twin's setting)
  (`scripts/bench/python/loaders.py`). Each runs `--warmup` untimed
  epochs, then `--epochs` timed ones.
- **Blocks.** A block runs one cell's arms back to back in shuffled
  order; each round runs every block once, in shuffled order, from
  `--seed`. A ratio is the median over blocks of rktorch over its own
  block's PyTorch arm, so drift between blocks, about 2× on the lab host,
  cancels. Each block waits for fewer than `--max-load` busy cores (2 by
  default); each arm records the outside load as Table R does, counting
  the waited-for children's CPU as the suite's own, and a block with an
  arm at or over the limit, or an error, is dropped and counted.
- **Records.** Each arm adds `round`, `block`, `order`, `pipeline`,
  `workers`, `arm`, `racket`, `load_outside`, `samples_per_s` or
  `main_steps_per_s` and `ops_per_s`, `gc_ms` and `gc_count` (Racket's
  over every OS thread, PyTorch's main process only), the OS threads at
  baseline and at peak, each PyTorch worker's peak (`worker_threads`),
  the intra-op thread count and peak RSS.
- **Worker threads.** rktorch's workers are threads in its own process,
  started per traversal and gone when it ends, so a timed sampler misses
  a short epoch's team. Instead, a rktorch loader arm counts
  `/proc/self/task` at every batch it receives: over a worker-free
  traversal of the same pipeline (`os_threads_idle`, up to 256 samples)
  and over its warmup traversals (`os_threads_active`, null at
  `--warmup 0`). The collector's sweeper threads, which never exit, are
  started before both. The summary's rk threads per worker is
  (active − idle) ÷ w; PyTorch's is its busiest worker process.
- **K3.** After the blocks it runs `scripts/bench/op-cost.rkt
  --suites ops,pytorch --threads 1,8` for `--k3-reps` reps (default
  `--rounds`, 0 skips) and reads K3 from its records.

The summary has, per Racket version: the #555 done-when rows (Table H
w4 ≥ 3× w0; rk ÷ py ≥ 0.5 at w4 for each Table H pipeline; main's
training rate at w4 ≥ PyTorch's; K3 ≤ 2×), each met, unmet or n/a; Table
H, samples per second with both ratios, GC ms, collections and GC µs per
sample (K6), and OS threads per worker; w4 ÷ w0 on each side; the
training arm; and K3. Given two versions' records, it adds rk ÷ py by
version.

A 9.1 run needs a checkout whose `compiled/` and `PLTUSERHOME` are 9.1's:
a separate worktree with Racket 9.1 first on `PATH` and its packages
installed as `nix/matrix/racket-cell.sh install` does.

## M1: where the multi-worker loss goes (#555)

`scripts/bench/m1.rkt` attributes the loss a loader takes at w workers
against an ideal w0 ÷ w. It reuses M0's blocks, arms, outside-load rule
and `cell-args`, with one rktorch arm per block that times itself
(`scripts/bench/m1-cell.rkt`) and M0's PyTorch arms beside it at a
default trip (`py` at w0, `py` and `py persistent` at w > 0):

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RKTORCH_CIFAR10_PNG_DIR=~/.racket/rktorch/cifar10-png
nix develop -c taskset -c 0-8 racket scripts/bench/m1.rkt --tree master --rounds 5
nix develop -c taskset -c 0-8 racket scripts/bench/m1.rkt --rounds 2 --trips 32,64,128
nix develop -c taskset -c 0-8 racket scripts/bench/m1-registration.rkt > registration.jsonl
racket scripts/bench/m1.rkt m1-*.jsonl registration.jsonl > m1.md
```

- **Cells.** `cifar-png` and `jpeg` (M0's) at `--workers` (0, 4, 7) and
  `--trips` (`-`, Racket's own collect trip, or whole MB). A trip cell has no
  PyTorch arm. A block missing an arm is dropped, as M0 drops one.
  `--out-dir` inside the checkout is refused, and so is more than one
  ATen intra-op thread.
- **Spans.** The rktorch arm wraps the dataset and the collate, and
  steps the traversal itself, so every batch build, collate, `next` and
  step is a span with its OS thread (`gettid`, `pthread_threadid_np` on
  macOS; a host with neither refuses the cell), wall clock and that thread's CPU clock
  (`CLOCK_THREAD_CPUTIME_ID`). Each collection comes from the `GC` log
  topic with its mode, real interval, CPU and the ledger's published
  live entries when the listener saw it (read without a flush, so up to
  64 unflushed entries per thread behind). The log does not say which
  thread collected.
- **CPU, off-CPU and GC.** A collection runs on the OS thread that asked
  for it, beside the collector's sweeper threads: the share that thread
  sweeps is in its CPU clock and the rest of its wait is off CPU, and
  every other thread waits for it off CPU. A span's off-CPU time is its wall less its CPU,
  and its GC overlap is an annotation beside the two, never subtracted
  from them.
- **The split, per block.** Per sample, worker-summed and ÷ w: the
  build's CPU and off-CPU time against w0's, less the build time outside
  every timed epoch (a build straddling an epoch's end is clipped to it),
  the workers' idle time before their first build, between builds,
  after their last and for workers that built nothing, less main's
  serial w0 work. Each block's loss less those terms is its residual,
  zero when the spans cover each worker's epochs exactly; the table has
  the median of each term and of the residual over the blocks, beside
  the build GC overlap Δ and PyTorch's own loss for both of its arms.
- **Counts.** One more traversal in each w0 arm counts registered
  tensors, ledger charges and native crossings per sample, through the
  race and crossing hooks; it is not timed.
- **Registration.** `scripts/bench/m1-registration.rkt` runs a four-op
  mix (narrow, add 8×8, scalar add, zeros 8×8) at 1, 2, 4 and 8 threads,
  as `scripts/bench/op-cost.rkt`'s ladder does, at the layers kept
  (handles freed off the measured thread, by one freeing thread in
  batches of 16384 per measured thread and the rest after the window;
  its record has `kept_pending_peak`, the most handles waiting on that
  thread), raw (freed inline), guardian only,
  `lifetimes` set only, registered (both), accounted and facade, and the
  CIFAR chain. Each piece is a difference of two layers that pay the
  same free on the measured thread (guardian and registered against
  kept, `lifetimes` against raw, the inline free as raw against kept),
  in µs per op with and without the real time of the collections inside
  the timed window, and in KB per op. A record's window opens at
  `window_start_ms`, the wall clock read as the timed loop starts, and
  closes at `window_end_ms`, that plus `elapsed_ms`; `gc_real_ms` is the
  union of the logged collections' real intervals clipped to it, so it
  never exceeds `elapsed_ms`. Every measured thread waits through a
  collection, so the net time takes `gc_real_ms` off each thread's. The free piece is net of kept's
  own cost of reusing memory late and from another OS thread; a cell is
  marked `(backlog)` where the freeing thread fell more than a batch per
  measured thread behind.

Records go to `--out-dir` as `m1-<tree>-<racket>-<stamp>.jsonl`; the
summary has the split, GC against live entries per trip, and the
registration pieces, one table per Racket version.
