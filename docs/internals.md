# rktorch internals: native memory management

rktorch tensors are libtorch tensors. Racket sees each one as a small
wrapper struct; the buffer — megabytes of float32 on the host or the
GPU — lives on the native side, invisible to Racket's GC. The job of
this layer is to make the GC see those bytes, so that ordinary
collection keeps native memory honest on every device.

## Indirection

```
  (tensor ...)              Racket struct: prop:cpointer + cached shape
      |
  cpointer 'Tensor          tagged handle; tag flips to 'Tensor-freed
      |                     after any free attempt
  tr_tensor*                C heap object (one per handle)
      |
  at::Tensor                libtorch value: refcounted TensorImpl
      |
  Storage -> DataPtr        the buffer, owned by libtorch's (caching)
                            allocator on CPU, CUDA, or MPS
```

Two handles may share one storage (views). Freeing a handle drops one
reference; the buffer is released when the last reference goes. On
CUDA and MPS the caching allocators usually just return the block to
their pools.

## Generated ops in library code

Library modules call an op through its `torch/foreign.rkt` name (`copy!`,
`addcmul!`, `addcdiv!`) wherever one exists, and through `torch/generated.rkt`
under a `g:` prefix for the ATen overloads `torch/foreign.rkt` does not bind.
An optimizer step also takes `g:mul-scalar!` and `g:sub-tensor!`: the
contracts of `mul!` and `sub!` read each tensor operand's dtype, a crossing
per read. An op whose ATen name starts with `_` is bound only when
`codegen/private-ops.txt` lists it. The prefix keeps a generated name from
shadowing the public one, and shows at the call site that the binding is
uncontracted.

Several wrappers can share one native tensor: `positive` returns its input. So
an in-place op PyTorch's schema tags `inplace_view` (`t!`, `squeeze!`,
`as-strided!`) advances one process-wide count, in one uninterruptible region
with the native call and whether or not the call succeeds. A wrapper records
the count its shape was read at. When the two differ, the next shape read asks
the native tensor and records the new count, so each live wrapper pays one more
read after a reshape. A bare list of dimensions stands for the count 0: a
wrapper built from a handle and a shape, as `with-gradients` builds a
gradient's from its parameter's shape, is believed only while the process has
reshaped nothing in place. A freed wrapper keeps the last shape it knew. These
ops leave the receiver's memory charge as it was.

The tag misses the ops that resize their receiver. `addbmm_` and the `set_` and
sparse resize families are denied (#725).
`resize_` and `resize_as_` carry it and are denied as well: they allocate in
place, past the ledger, the pressure check and the OOM retry (#725).
`torch/tests/inplace-resize-test.rkt` gives every other in-place op larger
arguments on dense CPU tensors, and compares each shape with the native one; it
leaves out the ops on tensor lists. A sparse receiver is still resized without
the count: by `copy!` and `foreach-copy!` from a sparse tensor of another size,
and by `mul-tensor!`, `multiply-tensor!` and `ldexp!` with a larger dense one.
Its wrappers keep the old shape and its memory charge the old size (#725). A
sparse tensor comes only from a gradient today, as of `gather` with
`sparse_grad`.

As with any other op, one thread must not read a tensor while a parallel
thread reshapes it.

## Tensor lifetime

Every tensor-returning binding carries the `tensor-allocator` wrap
from `torch/foreign/raw/memory.rkt` (for generated ops, the
`define-generated-op` expansion inserts it). The wrap does two things: registers
the handle with its kind's guardian (`reap-when-dead!`, below), in one
`call-as-uninterruptible` region with the raw call, and charges the pressure
ledger below. The region stays on the caller's OS thread, and a break or a
`kill-thread` waits for it, so no handle escapes unregistered. Nothing in
`torch/foreign` or `torch/runtime` uses `ffi/unsafe/alloc` or enters atomic
mode: a parallel thread's atomic section runs on the main OS thread and waits
for it. Nothing under `torch/foreign` calls `register-finalizer`, and only
`torch/runtime/reaper.rkt` makes a guardian.

Death has two paths:

| | explicit (`tensor-free!`) | reaper |
|---|---|---|
| entry | `tr-tensor-free/checked` | `release-dead-handle!` |
| error behavior | raises | swallowed + counted |
| the other path | the reaper loses the lifetime's claim | the explicit free already claimed it |
| when | deterministic release | the default |

The explicit path first takes the handle: with breaks disabled, one
compare-and-swap moves the wrapper's `state` from `'live` to `'freeing`.
Only the thread whose swap succeeds goes on; every other free of that
wrapper raises `exn:fail:contract`. The take retries a spurious CAS
failure and loses only when the state is no longer `'live`. The winner then claims the handle's
*lifetime* (`torch/foreign/raw/memory.rkt`): a second CAS on the state box
the reaper claims too, from `'live` to the freeing thread. It unaccounts
the handle and releases it, and the native release, the `'Tensor-freed`
cpointer tag and the lifetime's `'freed` share one uninterruptible region,
so no kill leaves a released handle tagged live. The tag flips even
when the free raises, since an attempted free consumes the reaper
backstop and a live-looking tag would invite use-after-free. A thread
killed mid-free, before that region, leaves the wrapper `'freeing` and the
handle to the reapers, which may claim a lifetime its dead claimant
holds. A reaper takes any thread's claim on a dead handle without asking
`thread-dead?`, which suspends and so cannot run in its region: a free in
progress keeps its handle reachable from the freeing thread, so a thread
holding a dead handle's lifetime has left the free before its release.
Killed at `free-unaccounted`, after the unaccounting, it leaves a live,
usable tensor that is off the ledger and its phantoms,
until a reaper releases it. The `state` setter is not exported by
name, though the struct info still carries it.

The batched free (`tensors-free!`, `free-handles!`, one `tr_tensors_free`
crossing) takes and claims each handle the same way, skipping a wrapper
or lifetime it does not win instead of raising, and releases only the
handles it claimed, in one region that flips every tag and lifetime.

The reaper does not read the wrapper's state, and cannot: the handle is
registered inside the raw call's region, before any wrapper exists, and
some handles never get one (the printer's slices). `release-dead-handle!`
looks the handle's lifetime up in `lifetimes` instead,
`(struct lifetime (state charge))`, and makes the same claim. A handle a
live explicit free took is not its to release, and it neither releases it
nor counts the run; a handle with no lifetime is a counted failure. A
handle is reported only once no thread can still call `tensor-free!` on a
wrapper holding it, so the wrapper's claim and the lifetime's never
disagree. Chez has no way to unregister one object, and none is needed.

The reaper's release runs inside the batch's **uninterruptible region** on
a reaper thread, under one total fault handler per batch. A release that
raises hands its handle and the raise to the kind's `#:failed` procedure,
and the batch resumes with the next handle; with no `#:failed` the raise
counts as a reaper escape. The tensor kind's, `dead-handle-failed!`, flips
the handle's tag and lifetime and counts the run as failed. Raising or
blocking is not an option there, so a failed native free becomes
an incremented counter (`finalizer-failures`) plus, up to a bound of
eight, the exception's message — read both with
`(finalizer-diagnostics)`, which also reports total runs and live
ledger entries, and is dumped to stderr at exit under
`RKTORCH_MEM_TRACE` (any value). The handler that records this carries a total
guard of its own, because it is the direct body of that catch and an
escape from there is a process death, not a raise. One
outcome bypasses both paths: a C++ throw during storage release
unwinds through libtorch's own noexcept frames to `std::terminate`
before any handler can run — `finalizer_death_test.cpp` pins this.

Racket starts a finalizer thread at the first registration in each
namespace (each instance of `ffi/unsafe`'s finalizer module, so each
module registry and each place), and parallel threads that race that
registration can each start one (`torch/tests/finalizer-thread-test.rkt`).
Tensors no longer use it in the main place, but the loader's workers, scope
guards and user code do, so `torch/runtime/reaper.rkt` registers a
finalizer as it is instantiated, in every place: its canary (below) in the
main place, and a no-op in any other, where tensors are released on that
thread. Every finalizer then runs on one thread per place, provided `torch`
is required before any parallel thread registers a finalizer in that
namespace; a program whose parallel threads register through another FFI
library first can already have several.

### Reapers

`torch/runtime/reaper.rkt` releases dead handles. A *kind*, `(reaped name
release #:failed failed #:after-batch after-batch)`, is one ordered Chez
guardian, its release procedure, the procedure a raising release hands its
object and the raise to, and the procedure run once after each batch, made
once at module level: `tensor-reaped` for tensors (`release-dead-handle!`)
and one per `registering/release` call site (the generator). The loader's
own "reaper" in `torch/data/workers.rkt` is unrelated.

`reap-when-dead!` is the hot path and carries no contract. Its contract,
in prose: `(-> reaped? heap-object/c void?)`, where `heap-object/c` rejects
fixnums, characters, booleans, `'()`, `#<void>` and `eof`. It is one
guardian registration, a push onto the calling thread's own list, with no
representative, no closure and no lock. `wake-reapers!` and
`reap-after-collection!` run on accounting ops too, and carry none either:
each is `(-> void?)`.

- **Ordered, with no representative.** An ordered guardian reports an
  object only when nothing it reaches is reachable from another pending
  ordered entry, which `register-finalizer` is too (Racket's late will
  executor is an ordered guardian keyed by the object alone). Chez's
  `gc.c` sweeps the representative of an ordered entry as reachable, so a
  representative that reaches the object, a closure over it or a pair,
  keeps it from ever being reported: 0 of 1000 against 1000 of 1000 with
  none. An unordered guardian reported all 1000 objects that a
  `register-finalizer`'d holder still reached while every holder's will
  was pending, which would free a tensor a user's finalizer is about to
  use; ordered reported none until the wills had run (`reaper-test`, L2
  and L3). A pending object's weak keys survive in both modes, so
  `lifetimes`, the fold and I1 agree between a collection and its release.
- **The take lock.** The guardian's take is an unsynchronized
  read-modify-write: four parallel threads taking from one guardian
  without a lock faulted with `invalid memory reference`. Every take holds
  `make-uninterruptible-lock` for at most a batch of 32 primitive takes
  and nothing else; the lock order is the take lock, then the ledger lock.
- **Batches and tickets.** Under the lock a thread takes up to 32 objects
  across the kinds, numbers them from a ticket counter, and adds the
  batch's first ticket to the in-flight list with a CAS at site
  `'reaper`. It releases the batch, then removes the ticket with a second
  CAS, so on arm64 no drain sees it gone before the frees. Every taker
  publishes its batch this way: a reaper, a thread's first accounting
  after a collection, and a drainer helping, so a drain sees every batch
  taken before it began, whichever thread holds it. Taking and releasing
  are one uninterruptible region, so a kill waits for the whole batch. A
  kind's `#:after-batch` hook runs once per batch it appears in, before
  the ticket's removal: the tensor kind's flushes the thread's tally, so a
  drain that returns `#t` sees the releases in the shared counters. The
  take lock's release (`with-take-lock`) and the ticket's removal run on a
  raise too, though nothing under either raises today but a test's CAS. A
  reaper that took a full batch while another is parked wakes one more.
- **Parking.** A reaper marks itself parked with a CAS, takes once more,
  and if that finds nothing waits on its own OS semaphore outside any
  region. A parked reaper is deactivated at the Chez level and never
  holds up a collection. A Racket semaphore or `sleep` would cost the main
  thread's scheduler a turn on every wake. Each reaper has its own
  semaphore because Racket's `os-semaphore-post` signals only when the
  count was 0: two posts to one shared semaphore wake one of two waiters,
  and the other sleeps with the count at 1.
- **Wakes.** Two sources, both tied to collections. `wake-reapers!`
  claims one parked reaper with a CAS on its mark and posts that reaper's
  semaphore, so a second wake reaches another reaper while the first one
  woken is still awake. A woken reaper that found nothing and marked itself
  parked again can take the next wake itself; with none parked a wake
  posts nothing. The latch,
  `wake-after-collection!` in `torch/foreign/raw/collector.rkt`, runs at
  the end of `collect-under-pressure!`: a thread's first accounting after
  a collection, on any thread, takes and releases one batch itself
  (`reap-after-collection!`), then wakes a reaper. A reaper woken first
  could take the batch and lose its CPU while holding it: on two pinned
  CPUs the #377 conv loop then ended with up to 4 results still charged
  that only a drain released, and 1 run in 20 went over L19's bound. The latch is per thread, a weak
  box in a thread cell that the collection clears. The canary is a
  `register-finalizer` box that wakes them and re-arms itself; it runs on
  the finalizer thread whenever main's scheduler runs, and covers main
  doing pure-Racket work with no tensor ops. Neither alone suffices: with
  main blocked and only workers collecting, the canary woke the reapers
  once in 1695 collections. A tensor op no longer yields after a
  collection.
- **The op's own collection.** The collection an accounting's charge
  makes due is still pending when the latch is read: Chez performs it at
  the thread's next event check, which lands after the op has returned.
  So `wake-after-collection!` first runs Chez's `$event` (outside atomic
  mode), which performs a pending collection on the spot, and the latch
  then sees it. Without it an op never released what its own collection
  found: on 9.1 the #377 loop ended with that cycle's results untaken or
  in flight on a reaper in 4 runs of 10 on two pinned CPUs, against 0 of
  10 when the latch still slept: its `sleep 0` entered the scheduler,
  which performed the pending collection and ran the finalizer thread
  before the op went on. `$event` costs about 40 ns an accounting
  (`torch/tests/reaper-test.rkt`, "an op whose charge makes a collection
  due").
- **Count and lifetime.** `RKTORCH_REAPERS` (1 to 16, default 2) reapers,
  read once at load, start as `#:pool 'own` threads under
  `make-custodian-at-root`, so a user's `custodian-shutdown-all` leaves
  them running. They start once per namespace of the main place (each
  sandbox evaluator has its own) and never exit. One reaper saturates
  near 130k frees/s.

A native fault is the exception to "swallowed and counted". Racket CS reports a
segfault as an exception whose message begins `invalid memory reference`. One
arriving at that guard means native memory may already be corrupt: every later
free can fault too, and in #76 and #82 that became a cascade that ignored
SIGTERM.

So the first fault latches the library. `note-native-fault!` in `torch/foreign/raw/fault.rkt`
writes one line with write(2) and sets the latch. `define-torch` wraps every
binding in `latched`, so from then on each native call raises without entering
native code. That is one `unbox` per call, and it sits beneath each binding's
own `#:wrap`.

The same check sits in the two other catches broad enough to swallow a fault:
the tensor printer and `account!`. The RNN weight flatten, which reads any
other failure as cuDNN refusing the layout, lets a fault through instead.

A fault in a caller's own native call still raises to that caller and latches
nothing. `RKTORCH_ON_NATIVE_FAULT=exit` replaces the latch with `_exit(70)`,
which bypasses ports and exit handlers.

Racket 9.1 returns from a native fault with Chez's interrupts disabled one
level deeper than before the call. A `#:pool 'own` thread left in that state
never joins a collection, so every later collection waits on it forever; 9.3
does not do this. Every catch that survives a fault therefore uses
`with-fault-handlers`, which records the interrupt depth on entry and restores
it before the handler runs: release counting and accounting in
`torch/foreign/raw/memory.rkt`, the tensor printer, and the trainer's failure
recovery in `torch/train/private/dispatch.rkt`. On 9.3 the restore is a no-op.

## Phantom-bytes accounting

`make-phantom-bytes` is Racket-CS's way to charge native allocations
to the GC. `tensor-allocator` records each tensor's `nbytes` in its
lifetime's `charge`, in a table keyed weakly by the handle
(`lifetimes`); an unaccounting takes the charge by CAS to `#f`, so exactly
one subtracts it:

- weak keys: the entry — and its charged pressure — vanishes with the
  handle; no lifetime coupling beyond the allocator wrap itself.
- `nbytes` is the *view's* extent: views over-charge shared storage,
  a narrow view under-charges its large storage. Over-counting is safe
  for pressure; the approximation is deliberate. The C count of an
  expanded view wraps past 2^63 bytes: one that comes out negative is charged
  the largest int64, any other as it stands, so a float32 view of 2^62
  elements is charged 0.
- a failed size probe charges 0 — accounting is best-effort and never
  a new failure mode on the allocation path.

**One phantom pair per account, moved at a flush (#508).** An entry holds
no phantom. Every `make-phantom-bytes` and `set-phantom-bytes!` takes Chez's
process-wide `S_tc_mutex` (`alloc.c`, `S_phantom_bytevector_adjust`), 3.4 µs
a call at eight threads whichever phantom it touches, so the phantoms move
only when a tally flushes (`torch/foreign/raw/phantoms.rkt`). Each account
holds two: an *old* phantom made with the account, and a *young* one made
again after each collection. Together they hold the account's shared live
bytes, clamped at 0 and below 2^59, since Racket cannot make phantom bytes of
2^60; the young one holds the bytes charged since the last
collection, net of that interval's releases, and the old one the rest. The
young one is the point: Chez fires a collection once gen-0 bytes plus the
phantom bytes of *gen-0 phantoms* reach 8 MiB, and a phantom made before the
last collection is no longer in gen 0. One long-lived phantom ran one minor
collection over 4,000 ops at a steady 10 MiB live, against 332 for a phantom
per entry; the pair runs the per-entry count (331).

- **Epochs.** A collection is seen through a weak box whose value nothing
  else holds (`charge-epoch`): a collection clears it, and the next charge
  installs a fresh one. An entry records the epoch it was charged in, and a
  release counts against the young bytes only while that epoch is live, as
  a per-entry phantom released before it was promoted lowered gen 0.
  `young-count` is the pair of an epoch and its bytes, so the first count
  after a collection starts a new one, and a young phantom of a dead epoch
  rolls into the old one at the next sync. A tally's pending young bytes
  carry the epoch of the entries they count: a gather into a tally whose
  epoch has ended tags it with the entry's epoch, not the current one, so a
  release whose epoch ended after it read it as live stays tagged with that
  epoch. Once the tag's epoch has ended, a later charge or the flush carries
  only what is above 0 into the next one. A negative gathered into a tally
  whose tag is another, live epoch counts as 0: no caller gathers one, since
  a release reads its epoch and gathers in one uninterruptible section on
  the tally's own thread, the only writer of its tag, and an epoch it reads
  as live is the newest. A negative count reaches the
  shared count only when its tag is the shared count's epoch
  (`note-young!`); otherwise it counts as 0. So a collection that lands
  between a release reading its epoch as live and its bytes reaching the
  shared count drops the release, whether it lands before the gather, in a
  flush between taking the pending bytes and counting them, or on an
  adopted release, which counts straight into the shared count; it never
  lowers the next epoch's count.
  The tag is a box beside the count, not a pair with it, so a charge
  allocates nothing (a pair per op cost 40 ns at eight threads): only the
  tally's own thread writes the tag or adds to the count (a flush on
  another thread only takes the count), clamping the count before it
  re-tags it, with `memory-order-release` between; a flush reads the tag, then
  `memory-order-acquire`, then takes the count, so a count it reads as live
  was clamped first, and a re-tag it misses drops a release's negative
  bytes, which only over-counts.
  Pending charges do carry over, so across a collection the young figure can
  over-count by what the tallies held pending, which only adds pressure; it
  never under-counts. The shared count never goes below 0 either. A
  release counted young and flushed after its epoch ended would otherwise
  start the next epoch below 0, and that epoch's charges would land on the
  old phantom, the only pressure that could end it: charging 8 MiB and
  releasing it at once ran 2 minor collections per 100 calls against
  master's 11. A count held at 0 can only put bytes on the young phantom
  that the old one should hold, which adds pressure and ends the epoch.
- **The sync.** A flush moves its tally's pending live and young bytes to the
  shared counters, then `sync-phantoms!` sets the pair to the counters, one
  or two `set-phantom-bytes!`, lowering before raising. The sync is claimed
  by a CAS; a thread that finds it claimed leaves its bytes to the claimant,
  which looks again after letting go (fenced, so the look cannot pass it)
  and at most four rounds in all, so threads that keep flushing cannot keep
  it there. Every reader's `flush-tallies!` syncs every account it has a
  slot for, so what a claimant left reaches the pair at the next reader or
  flush. Concurrent flushes of one account cost one claimant's sets, not
  one per thread. A sync that finds the claim free and the pair already at
  its targets returns without claiming: a reader's `flush-tallies!` syncs
  every slot, and a claim, which installs a cleanup, allocates (about 12 KB
  per item on `librispeech-dataset-test`'s heap check without the shortcut). The claim is taken inside the flush's uninterruptible
  region, so a kill never strands it; `with-claim`
  (`torch/foreign/raw/cas.rkt`) lets it go in a cleanup, so an exception
  does not either. It is no lock: nobody waits on it, and the lock order
  (take lock, then ledger lock) is unchanged.
- **Fences.** The claim guards plain fields (the cached byte counts, the
  young phantom, its epoch), and Chez's CAS on arm64 is a bare
  `ldxr`/`stxr` with no barrier (`asm-cas`, `s/arm64.ss:1991-2003`, Racket
  9.3), so `with-claim` fences as rumble's own lock does
  (`rumble/lock.ss:94,129`):
  `memory-order-acquire` after taking the claim, `memory-order-release`
  before letting it go. The look again is a store-load race on both sides
  (a flusher adds to live and then reads the claim; the claimant lets go and
  then reads live), which needs a full fence, and Racket has no
  `memory-order-full`. `memory-order-release` is one where it matters: on
  arm64 it emits `dmb ish`, a full barrier, while acquire emits only
  `dmb ishld` (`asm-fence`, `s/arm64.ss:2008-2014`); on x86_64 both are no-ops
  (`cpprim.ss:3339-3350`), and the store before each look is a CAS, which
  is `lock cmpxchg` there (`s/x86_64.ss:1194-1198`) and so already a full
  barrier. `with-claim` therefore issues `memory-order-release` before
  taking the claim, after the caller's add to live, and again after letting
  it go, before the claimant's look. The settled check reads the cached
  fields outside the claim only after the same fence, a free claim and
  `memory-order-acquire`, so it sees the last claimant's writes. riscv64 and loongarch64 take the same
  inline but are not checked here.
- Adoptions and adopted releases, which write the shared counters under the
  ledger, sync the pair there.

**GPU bytes charge 1:1 with host bytes into the same pool.** This is
the point of the design: pressure scales with total native footprint,
so the ordinary GC cycle collects dead CUDA tensors as gracefully as
host ones — user code never calls the collector by hand.

### Pressure-driven collection

The policy lives in `torch/foreign/raw/pressure.rkt`, under the ledger:
`torch/foreign/raw/memory.rkt` tells it of every accounting and release
(`note-accounted!`, `note-unaccounted!`, `box-cas!` updates of the
device's `live`, `since-check` and `since-sample`, in the same region as the
charge) and asks it to act. The accounts and their lock are
`torch/foreign/raw/accounts.rkt`. It binds no C itself. Its two readings, a
device's capacity and its allocator's allocated bytes, are bound in
`torch/foreign/raw/device.rkt` with the rest of `device.cpp` and handed down by
`install-device-queries!` when that module is instantiated, because
`torch/foreign/raw/device.rkt` sits above the ledger and requiring it from below would
be a cycle. One collection runs at a time (`call-as-the-collector`): a
second thread that finds a trigger due while the first is collecting
skips. The claim is a CAS on a box naming its thread, so one killed
mid-collection, whose `dynamic-wind` exit never runs, stops holding it.

Phantom pressure keeps Racket's generational collections running, and
on a GPU training loop they free most of a step's intermediates within
the step, provided the reapers release them. A collection only finds a
dead handle; its storage and its charge stay until a reaper releases
it. Without that the charge of every dead result piles up until Racket's
next major, which reclaims nothing but that backlog: 8 MiB results ran
three majors per hundred calls, about 1 ms a call on any device (#377).
So the backstop, `collect-under-pressure!`, ends with
`wake-after-collection!` (`torch/foreign/raw/collector.rkt`): a thread's
first accounting after a collection wakes the parked reapers, which run
on cores of their own while the op goes on (`torch/tests/finalizer-turn-test.rkt`).
`on-main-os-thread?` (`torch/runtime/main-thread.rkt`, re-exported by the
collector) is the OS thread a green thread runs on, read when the module
is instantiated, even from a parallel thread.

Two things escape them (#145, measured with
`scripts/bench-memory-pressure.rkt`):

- a slow residue of handles promoted past the young generations, about
  12 MiB per step on a 15 GB working set;
- the fatal one: when Racket runs a *major* collection in the middle of
  a forward pass, every intermediate alive at that moment is promoted
  to the oldest generation, and Racket does not run another major until
  memory use has grown past `n + 8192·√n`, `n` being the bytes left
  after this one (rumble's trigger, `memory.ss`, Racket 9.3; phantom
  bytes count toward it). That is a doubling at 64 MiB but only 8% at
  10 GB, and a promoted working set is what fills that room. That step's
  storage stays behind, and on a card more than half full the next
  step's `backward!` fails first.

The ledger closes the gap itself, first at the trough and then with a
backstop at the peak.

**The trough.** `backward!` ends by calling `collect-at-trough!`. At that
moment the graph has been released, the forward's intermediates are dead
and almost nothing is live, so a full collection reclaims the most,
promotes the least, and leaves Racket's trigger a small baseline to
grow from. The dead intermediates have aged past the nursery by
then (a minor collection there was tried and reclaimed next to nothing),
so the collection is a full one, drained as below. It runs when the
ledger exceeds its *floor*, its size after the previous trough
collection and zero before the first, by a margin: the floor itself,
kept between 256 MiB and 1 GiB (`native-collect-margin` overrides it). A time budget spaces them: after a collection that took t, the
next waits t / `native-collect-budget`, 1/20 by default. Both are
parameters on the facade, with `native-memory-limit` and
`native-memory-fraction`, so a script can tune the policy for its own
machine by wrapping its loop in one `parameterize`. On the 35.7M-parameter
DDPM UNet at batch 224 that is a collection every three or four steps,
a peak flat at 15.0 GB against 13.9 GB for a hand collection on every
step, and 0.45 s per step against 0.42 s. Collecting at every trough
instead costs 30%.

A true `#:retain-graph?` leaves the graph and the forward's intermediates
alive, so that pass is no trough: `backward!` then only refreshes the
shadows, which keeps the new gradients charged, and leaves the collection
to a later pass or to the backstop. An explicit `#f` is a trough.

**The no-grad trough.** A sampling or evaluation loop never reaches
`backward!`. Its trough is the return of an *outermost* layer call with
gradients off: `call-layer` in `torch/nn/private/layer-core.rkt` marks the
continuation for the extent of a call, so a nested call sees the mark
and only the outermost return reaches `collect-at-forward-trough!`,
which checks the grad mode and calls `collect-at-trough! #:young? #t`.
`gen:layer` derives `prop:procedure` from `call-layer`, so applying any
layer, hand-written ones included, goes through it, and the generic's own
dispatch never leaves `torch/nn/private/layer-core.rkt`: a hand-written `gen:layer` defines the
method and gets the trough without knowing it (#176). Applying a layer is
the only way to call one; a structure that also sets `prop:procedure`
itself is rejected as a duplicate property. `native-collect-at-troughs #f`
switches off both implicit troughs, this one and `backward!`'s (#172).
The mark unwinds with the continuation, so an exception leaves no state
behind. This garbage is young, so a minor collection goes first and a
full one takes what survives (handles that lived through a minor
collection during a long forward); the two stages split the budget.
With gradients on, the return of a forward is the peak, the graph
holding every intermediate, and nothing is done. On the #138 sampler
(1000 steps, a doubled batch of 60): window peak 14 GB down to 5.6 GB,
reserved 14.6 GB down to 6.0 GB, 70.7 s against 67.4 s.

**The backstop.** A collection at the peak is the wrong moment, since it
promotes that step's live intermediates and so sets up the next one,
but it is the only moment available to a loop with no `backward!`, and
the last defence when a trough collection is not yet due:

- Each device has one `account` record: live bytes, bytes accounted
  since the last check and since the last allocator sample, that sample,
  the backstop's current interval, the cached capacity mark, the
  trough floor, the shadow below with its byte count, when the
  backstop may next empty the device's cache, and the trial the last
  release is on (below). `account!` updates it
  through `note-accounted!`, so a
  check is one table lookup and field reads. The counters are a `stats`
  record, the two next-collection times and the thread inside a
  collection a `schedule` record, and the three device queries handed
  down from `torch/foreign/raw/device.rkt` (capacity, allocated, release) a `queries`
  record in `torch/foreign/raw/device-queries.rkt`. The three byte counts
  and the entry count are boxes updated by CAS; every other field is
  written inside `with-ledger`.
- **Tallies (#508).** A charge or release writes its counts not to the
  shared boxes but to its thread's tally (`torch/foreign/raw/tallies.rkt`),
  reached through a non-preserved thread cell and registered in a strong
  list that a CAS updates. Eight threads CASing one shared box cost
  0.7 µs a CAS; a thread's own box costs 14–30 ns. A tally flushes after
  64 ops, once its pending live bytes reach the device's limit
  (`min(1 MiB, mark/512)`, or 1 MiB on a device with no mark, such as the
  CPU by default; 0 until the device's first gate, so before it every op
  flushes), once its pending since-check bytes reach it (so alloc/free
  churn, which leaves live near 0, cannot hold back more than a limit of
  the gate's count; `tally-checked!` adds the same bytes to since-check
  and since-sample and a flush takes both, so pending since-sample always
  equals pending since-check and needs no trigger of its own), and for any
  one tensor of the limit or more. That flush runs in the uninterruptible
  region of the charge or release that triggers it: `tally-op!/held`
  requires its caller to hold one. A device's limit only falls: a gate
  whose mark gives a larger limit leaves it as it is, so threads that see
  different marks (a per-thread `native-memory-limit` or
  `native-memory-fraction`) do not flush every tally at every other gate;
  only a reset (`forget-mark!`) unsets it, back to the first gate's start.
  Each fall, and each reset, sets the limit and flushes every tally in
  one uninterruptible region, so no tally holds counts built up under a
  larger limit once the smaller one is visible and the bound below holds
  with the current one: a kill of the gate's thread waits for the whole
  flush, where a kill between tallies would leave the smaller limit
  published with larger counts pending and no later gate to flush them.
  That flush runs in atomic mode, so it prunes only the tallies of
  collected threads. Each
  flush moves every pending count with a `cas-take!` and a `cas-add!` in
  one uninterruptible region, so a kill never strands an amount between
  them, and takes no lock. A flush counts itself in its tally's `moving`
  box around each slot's transfer, from before its first take until its
  young bytes are counted: the live and entry moves with their
  `tally-moving` points, the young take, the `young-taken` point and the
  `note-young!` all sit between the raise and the lowering. The sync comes
  after the lowering, so a sync that raises (with its claim held) leaves
  the count at 0 rather than every later wait on that tally spinning, and
  the bracket costs no cleanup frame (a `dynamic-wind` around the region
  took `librispeech-dataset-test`'s heap check from under 32 KB to 35.6 KB
  a ref). A count not yet taken is still pending, so a gap between slots
  hides nothing in flight. Every flush that promises its
  counts have landed (`flush-tally!`, so the reaper's `#:after-batch`
  hook, and each tally of `flush-tallies!`) waits after its own transfer
  for that count to reach 0: another thread's flush may have taken the
  tally's counts and not yet added them, and without the wait a drain
  could return `#t` with those releases still missing from the shared
  counters. The wait spins, since the transfer it waits for is a few
  CASes in an uninterruptible region on another OS thread (one on its own
  OS thread cannot be swapped out mid-region), and costs one `unbox` a
  flush when nothing is moving. Adoptions and adopted releases still write
  the shared counters, under the ledger. Every
  reader that decides or reports (`live-bytes`, `checks-seen`, the
  `native-memory-*` readers, `finalizer-diagnostics` and the sampler,
  before it takes the ledger) runs `flush-tallies!` first, which also prunes
  the tallies of dead threads once it has taken their counts: a killed
  thread has no exit hook, so its counts arrive at the next such flush.
  A tally is judged prunable before its flush, never after. Judged after,
  a thread that adds to its tally and dies between the flush and the
  judgement would be pruned with those counts still in it; judged before,
  a thread that dies after the judgement is kept, and that flush or the
  next takes its counts. A tally holds its thread weakly, and `thread-dead?` is asked
  whenever the flush is outside atomic mode, on any OS thread: a parallel
  thread asking it suspends to enter atomic mode, which is an internal
  error inside an uninterruptible region (the ledger's, or
  `with-uninterruptible`'s, both of which `in-atomic-mode?` reports) and
  safe outside one (a stress of six parallel threads flushing while
  killed and finished threads die, 60 s on 9.1 and 9.3, conserved every
  count and pruned every tally). Inside atomic mode a flush prunes only the
  tallies whose threads were collected. Registering a tally prunes as
  well, once the registry holds more than twice what the last prune left
  (and more than 32): CPU threads that each allocate and free without a
  mark never reach a flush of every tally, and without it the registry
  would keep every tally they made. That prune judges every tally the
  same way, flushes only the prunable ones (their young bytes with the
  rest, the same flush as everywhere else) and records what it leaves, so
  its walk is amortised O(1) a registration. The registry keeps its count beside the
  list, so the bound below reads R without walking it.
  The per-op gate reads the shared counts plus its own thread's pending
  ones, so the op that crosses the interval still opens it. Only a
  collection closes the gate, so an open gate flushes every tally only
  when it samples or when the unflushed reading plus twice R times the
  limit (`tally-staleness`, which leaves out the bound's in-flight tensor
  per thread) could be over the mark; flushing on every op of an open gate measured 2.3x
  slower than the shared counters at eight threads. Shared live is signed,
  since a release can be flushed before its charge, and readers clamp it,
  and each account's entry count, at 0. Between flushes the shared live
  count is off from the fold by at most the number of registered tallies
  times the device's current limit,
  plus one tensor per thread inside a charge or release; the current limit
  suffices because every fall is followed by a flush. The gate's interval and
  sample counts lag by at most the same tallies times the limit.
- `accounted`, which runs outside the registration region, checks
  after each accounting: accounted-since past the current interval and
  live bytes above the device's high-water mark means
  `collect-and-wait!`, the drain half of `collect-and-drain!`. On CUDA
  it leaves the cache alone, since emptying it is the OOM retry's
  business; on MPS see the release below.
- Live bytes are the larger of the ledger's counter and the allocator's
  own figure, sampled once per 1/32 of the mark in accounted bytes
  (`allocator-reading`, a parameter so tests can fake it). On CUDA that
  figure is `allocated`: handles the young collections free mid-step
  leave their storage with the autograd graph, where only the allocator
  can see it. On MPS it is `driver-allocated`, the cache included,
  because on unified memory the cache is host RAM (#175: an M2 Pro run
  read 2.4 GB allocated against 8.5 GB taken from the driver and a
  9.7 GB mark, and went 5.7 GB into swap while the backstop never
  fired). `torch/foreign/raw/device.rkt` installs the readings with
  `install-device-queries!`; each takes a device and dispatches on its
  type, so CUDA and MPS share one path and the CPU answers `#f`.
- On MPS a collection frees tensors into that cache without moving
  `driver-allocated`, so the backstop would fire, reclaim nothing
  measurable and back off. After a collection whose drain finished, it
  therefore also calls the `#:release` query, which `torch/foreign/raw/device.rkt`
  answers for MPS alone by emptying the cache. Releases are spaced in
  time, at least `release-spacing` (5 s) apart per device, not by the
  byte hysteresis: emptying is quick, but the blocks the next steps need
  then come from the driver again. A drain that ran out of time does
  not release, since finalizers still to run would refill the cache
  behind the release and spend its spacing.
- A release that brings the reading down is put on trial rather than
  credited. Emptying the cache lowers `driver-allocated` however little
  the collection freed, and when the mark sits below what a step needs at
  once the next step takes those bytes straight back: 08-diffusion at
  `native-memory-fraction` 1/2 on a 16 GB M2 Pro (#236) fired 188 times in
  782 steps for no gain in time or swap, because each release reset the
  interval. The trial ends at the first look that finds the reading
  under the mark after a further mark's worth of allocation, counted from
  the bytes accounted between samples, and after the release's spacing
  has passed; that look credits the release and returns the interval to
  an eighth of the mark, which until then stays where it was. A backstop
  collection before the credit means the release's bytes came back, and
  the interval doubles as it would for a collection that reclaimed
  little, whatever this one reclaimed and whether or not the spacing held
  its own release back. Requiring the spacing as well matters when
  allocation is fast: 07-asr's longest buckets account a mark in under a
  second on an M2 Pro, so a trial ended by bytes alone was credited before
  `driver-allocated` re-crossed the mark, and every backstop for the rest
  of the five seconds, its release `'spaced`, collected at the base
  interval: 28 to 40 collections in a few seconds at the end of an epoch
  (#245). The backstop's samples are one place to look; every trough is
  the other (`refresh-shadows!` reads the allocator there), because a
  drained trough collection resets the bytes-since-check count, and an
  interval backed off past what a step allocates would otherwise never
  open the gate to end the trial. A collection that reclaims without a
  release, as on CUDA, is credited at once as before.
- Every allocator sample may lower the shadow, never raise it. On MPS
  the trough charged the cache, and new tensors that reuse those blocks,
  or a release that empties them, bring `driver-allocated` down relative
  to the ledger; without the lowering those bytes would be charged twice
  until the next trough. What the graph holds mid-forward raises the
  reading, and is not charged. A cache emptied outside the backstop, by
  `mps-empty-cache!` or the OOM retry's `collect-and-drain!`, is followed
  by the same lowering, and a sample whose allocator cannot answer leaves
  the shadow alone. The lowering reads the ledger before the allocator and
  skips if the ledger has moved by the time it would apply, since another
  thread's tensor accounted or released in between would leave the two
  figures describing different moments. Both that check and the refresh's
  subtraction read the ledger through `live-bytes`, which flushes every
  tally first: a release still pending in another thread's tally when the
  allocator answered has already left the allocator's figure, and the
  unflushed ledger would count it, charging too little or lowering too
  far. Tensors that a finished collection moves into the
  cache are charged again by the trough's refresh after its collection;
  a backstop collection, mid-forward, does not raise the charge for them,
  and the backstop itself still reads `driver-allocated` in full.
- `collect-and-wait!` must really drain: without it a collection found
  13 GB of garbage and the next `backward!` still failed, the frees not yet
  made. It is `(collect-garbage)` and then `drain-reapers!`, which wakes
  the reapers and plants a fence in each kind's guardian: a fresh
  `reaper-fence`, registered and dropped, which the next collection
  reports after everything earlier, since the guardian queue is FIFO
  across collections. The drainer then helps, taking and releasing
  batches on its own thread until it sees every fence taken (by itself,
  or by a reaper, which writes the fence's ticket and drops it) or finds
  the guardians empty. That gives the ticket D₀; it then waits until no
  ticket on the in-flight list is below D₀, yielding with `(sleep 0)` on main's OS thread and spinning
  elsewhere. `#t` means everything any collection had found before the
  drain began has been released, however fast workers allocate; `#f`
  comes only at `drain-deadline` (2000 ms), which now guards against a
  hanging native free. The trough gets `#t` from the help and the fence,
  instead of running to the deadline.
- The mark is a share of the device's capacity: `tr_cuda_mem_get_info`'s
  total on CUDA and `tr_mps_memory_info`'s recommended maximum on MPS. The
  share is `native-memory-fraction` when set; unset, it is 80% on CUDA and
  50% on MPS, where the capacity is host RAM. On a 16 GB M2 Pro, 07-asr at
  80% peaked 6 GB into swap and at 50% about 2 GB, and ran fastest; 08-
  diffusion fired 5 times in 782 steps at 50% (#244). The capacity is
  cached once known, and a failed query on a device that should have one
  is retried after a second, so one early failure cannot switch the
  backstop off. The fraction is applied at each check, not folded into
  the cache, so a program may change it mid-run; `native-memory-limit` overrides it for every
  device and is how the CPU tests exercise the path. No capacity and no
  limit means the check is off. Both parameters, with the trough's margin
  and budget, live in `torch/foreign/raw/pressure-settings.rkt`, which reads
  `RKTORCH_MEMORY_FRACTION` and `RKTORCH_MEMORY_LIMIT` (MiB) once, at
  instantiation, as their initial values, and raises a user error naming
  the variable for a value that does not parse or is out of range.
- Hysteresis: the interval starts at an eighth of the mark; a
  collection that reclaims under 5% of the mark doubles it (capped at
  twice the mark), one that reclaims more resets it (a release only
  after its trial), and one whose drain ran out of time leaves it alone. A stalled drain also leaves the
  bytes-since-check counters and the trough floors where they were: it
  measured nothing, so it earns no credit, and the next allocation looks
  again. Looking is cheap; the mark and the trough margin still guard the
  collection itself. A working set that
  sits above the mark is therefore collected at a decaying rate instead
  of on every allocation.
- Never from atomic mode (`in-atomic-mode?` guards it), and the RNG
  wrap gets the check too: it runs after the draw, so it cannot
  double-draw.
- `finalizer-diagnostics` reports `trough-collections`, `trough-minors`,
  `pressure-collections` (the backstop) and `pressure-reclaimed` (bytes,
  all kinds).

**The shadow** (#213). Storage that only the autograd graph or libtorch
holds reaches no wrapper, so the ledger never charges it:
saved state such as a dropout mask or `layer_norm`'s statistics, and the
storage of a wrapper that died while the graph still holds it. At the
#145 failure that was 12.6 GB on the ledger against 21.4 GB on the card.
Each account therefore carries one more phantom, set to
`max(0, allocated − live)` from the same allocator reading the backstop
uses: the difference, so no ledger byte is charged twice, and zero on
the CPU, whose allocator keeps no count.

- It is refreshed by `refresh-shadows!` at every trough, *before* the
  trough collects, and at a trough whose collection
  `native-collect-at-troughs` has switched off, since the refresh is
  accounting and costs no pause. Refreshed before the collection, the
  full collection that follows sets Racket's
  next trigger with the shadow already inside it. Raised after that
  collection instead, it would sit above a trigger computed without it,
  and Racket would force a major early in the next forward. When the last
  stage the trough ran drained, a second refresh follows: that collection
  may have freed storage only a dropped graph held, and what the refresh
  changes is a charge the collection's own trigger already counted, moved
  rather than added. A stage whose drain ran out of time gets no second
  refresh, since finalizers still to run would be read as held storage;
  what the refresh frees counts toward `pressure-reclaimed`.
- A gradient is storage the backward pass wrote before any handle pointed
  at it, so the trough's refresh can already charge it. The first `grad`
  taken on a parameter since the last refresh takes the bytes it puts on
  the ledger off the shadow, so wrapping it moves the charge instead of
  doubling it. `tensor-allocator/gradient` does this in the ledger section
  that accounts the handle, so no refresh reads the handle's charge before
  the adoption moves it, and before the pressure check (`adopt-gradient!`,
  keyed by the parameter and a generation every refresh bumps), and takes
  at most what the shadow holds. The invariant is that at most one handle per
  parameter holds a positive adoption: a second `grad` taken while
  another handle still holds one moves nothing, even after a refresh,
  and the ledger charges that handle again, as it does any second handle
  on shared storage, while the shadow keeps covering the rest of what the
  graph and libtorch hold. The ledger entry records what its adoption
  took, and releasing the handle gives exactly that back to the shadow
  while the parameter still holds the gradient, then zeroes it; the
  release also lets the next handle adopt again (the entry points back
  at its parameter, weakly), so clipping and then a step charge each
  gradient once. `zero-grads!` drops the gradients, so `reset-grads!`
  zeroes what the adopting entry would give back
  (`forget-gradient-adoptions!`, from a weak table per parameter) in the
  same hold of the ledger lock as the native reset, and only once the reset
  succeeded: a handle taken before the reset frees storage nothing else
  holds, and gives the shadow nothing. An in-place move (`to!`) rebinds
  the gradient onto new storage along with the parameter, so it forgets
  the parameter's adoptions the same way once the native move succeeded:
  the storage they covered is gone, and the first `grad` after the next
  refresh adopts the moved gradient. No adoption is zeroed twice or
  left behind, yet the ledger can fall below what native code holds: a
  refresh while k handles to one gradient live sees it charged k times
  on the ledger and leaves it off the shadow, so once they are released,
  reset or not, the ledger is under by up to (k−1) gradients, and by one
  more when the first handle's adoption took less than the whole
  gradient, until the next refresh restores it (#400).
  It is over by each extra live handle's charge while that handle lives,
  and by the dropped gradients, which the shadow keeps charging until the
  next refresh, so one gradient set for one iteration. The optimizers
  and `clip-grad-norm!` release each gradient
  handle as its block ends (`with-gradient`, `with-gradients`), so after
  a step only the parameter holds a gradient and a reset frees it before
  the next backward writes another. `with-gradients` fetches every
  gradient in one native call that also reports each one's size and
  device, so its handles are accounted, and adopted, from those figures
  without reading them again.
  `reclaim-native-memory!` refreshes it too, once the caches are
  emptied, so memory a dropped graph held stops being charged at once.
  An allocator that cannot answer at a refresh leaves its device's charge
  as it was.
- It is not raised during a forward; the backstop's samples may only
  lower it (see the backstop above). Raised at those samples, one
  every 1/32 of the mark once its gate opens, it would track the graph as
  it grows and push Racket past its trigger at the peak. Measured on the
  #145 conv stack at batch 1024: 127 majors forced by Racket against 88
  with the shadow off, and a peak of 15.0 GB against 12.9 GB. Refreshed
  at troughs only, it matches the shadow off to within noise over three
  interleaved pairs. The internal `shadow-refresh` parameter keeps both
  placements and off, for `scripts/bench-memory-pressure.rkt`.
- `native-memory-unaccounted` reports it per device. Between steps it
  sits near zero; with a never-differentiated loss kept each step
  (`LEAK=1` in the bench) it climbs by about 540 MiB a step, and Racket's
  `current-memory-use` follows the device only while the shadow is on.

### In-place moves

`to` on a layer moves each parameter and buffer through
`tr_tensor_to_`, which rebinds the storage under the existing handle
(`Tensor::set_data`, the mechanism behind `torch.nn.Module.to`). The
handle's ledger entry recorded the old device and byte count, so the
Racket side re-accounts it (`reaccount!`: unaccount, then account) as
the same weak key — one entry per handle before and after, now in the
destination's bucket. libtorch releases the old storage at `set_data`
time when nothing else references it. A wrapper that aliased the
tensor before the move keeps its stale charge until it dies, the
documented over-count. The functional `to` needs no special
treatment: its result is a fresh allocation charged like any other,
and when nothing would change it returns the source object rather
than a second wrapper over the same storage.

## Thread safety

- The native side is safe by construction: `at::Tensor` refcounts are
  atomic, each handle owns an independent reference, and handles
  sharing storage may be freed in either order from any thread.
- MPS ops are safe on several OS threads at once only from libtorch 2.16,
  which the Nix build on macOS and the `torch-aarch64-macosx` package both
  carry. 2.14 kept its compiled Metal kernels in hash tables
  with no lock (`MetalShaderLibrary`), so two threads that first used a
  kernel at the same moment both inserted into them and corrupted the
  heap. Whichever thread allocated next found the damage, often well away
  from MPS code: a loader worker building an int64 tensor, a `strdup` on a
  Racket thread (#467). `mps-first-use-test` lines two threads up on
  fifteen first uses in each of eight processes. The shim also turns
  oneDNN off on macOS (`global.cpp`): 2.16's macOS build is the first with
  oneDNN, and its LSTM cannot create a primitive at batch size 1 with
  gradients off (#661).
- Every per-op ledger update is a CAS through `torch/foreign/raw/cas.rkt`'s
  retry loops: the wrapper's state, the lifetime's state and charge, the
  device's three byte counts, the ledger's entry count, the accounts table
  (a box holding an immutable hash), the collector's claim and the
  finalizer counts. A reset subtracts the bytes its collection saw, so
  bytes accounted during the collection survive it; a sample takes its
  bytes before it reads the allocator, so two samples at once never take
  the same bytes. The entry-by-entry fold survives as
  `native-memory-use/fold`, the cross-check the tests run.
- A CAS may fail spuriously, leaving its target unchanged (seen on arm64
  macOS), so no loop reads one failure as a loss: each re-reads and
  retries while the value it expects is still there. Every loop calls the
  primitive in `site-cas`, the test seam in `torch/foreign/raw/cas.rkt`'s
  `private` submodule, with a site from an enumeration the loops' `#:site`
  is checked against at expansion; `call-with-spurious-cas-failures`
  (`torch/tests/private/spurious-cas.rkt`) fails the first attempt at
  named sites.
- The rarely touched fields (sample, interval, capacity, floor, the
  shadow, release-after, trial, stats, schedule, generation, adoptions)
  are written under `with-ledger`, a re-entrant uninterruptible lock
  (`make-uninterruptible-lock`), not a semaphore: reapers take it in
  an uninterruptible region, where blocking is an internal error, and only to give an
  adoption back. Nothing inside it blocks, sleeps or posts; the one
  foreign call inside is `tr_tensors_reset_grad`.
- No reaper runs on main's OS thread; main releases tensors only inside a
  drain it called itself, or as the one batch its first accounting after
  a collection takes (R2). Taking and releasing are one uninterruptible
  region, and no reaper parks inside a region or while holding the take
  lock (R6). A reaper waits only on its own park semaphore, and nothing
  in the library kills or breaks a reaper (R7): `kill-thread` on an
  `'own` thread parked in `os-semaphore-wait`, or in a timed Chez `condition-wait`, never returned
  on 9.1 or 9.3, and one on a thread running back-to-back uninterruptible
  regions returns only once it catches the thread between two. A
  reaper's release must not block, sleep, `sync`, allocate tensors, take
  the collector claim or drain; a raise is caught and counted in
  `'escapes`. Reapers never wait on a drainer, the collector claim, main
  or any semaphore but their own, and never account, so they never reach
  `collect-under-pressure!`: the drainer waits only on the take lock and
  on batches, which cannot wait on it.
- Reapers run only in the main place, and nothing kills, breaks or stops
  one while the program runs: a process exits with status 0 while its
  reapers are parked (`reaper-test`, L15), and `plumber-flush-all` in a live program leaves
  them reclaiming. `exit` then runs libtorch's static destructors on main,
  and a reaper still releasing an MPS tensor races the one that frees the
  MPS allocator: the process died with SIGTRAP or SIGABRT, or faulted in
  the release and still exited 0 (#628). So the module registers an
  at-exit custodian callback, `close-reapers!`, which runs after `exit`
  flushes the plumbers and before any C++ destructor. Under the take lock
  it closes the reapers, so no later batch takes anything, and then it
  waits for the batches in flight (`exit-drain-test`). What is still
  unreleased goes with the process. Draining instead is not enough: a
  collection during the drain finds objects its fence does not cover, and
  their releases begin after it returns. The wait stops at
  `drain-deadline`. It allocates nothing, since an allocation could start
  a collection, which waits for a reaper stuck in C with no deadline; a
  collection that another running thread starts can still hold it up.
  The callback also turns breaks off, since a break that arrived during
  the wait would cancel the exit and leave the program running with closed
  reapers; they stay off for every at-exit callback that runs after it.
  Closing does not stop a loader worker that is itself using the device at
  exit, nor a non-main place, which releases with finalizers that nothing
  closes: a place holding MPS tensors can still begin releases after C's
  exit handlers start. In any other place `reaped` returns a kind whose
  `reap-when-dead!` is `register-finalizer` with one finalizer per kind,
  no reaper thread starts, a drain settles ffi's finalizer thread by quiet
  turns, since that thread runs only while the draining one yields, and
  `collect-and-wait!` first waits for a canary will, since a will
  executor is polled by the finalizer thread rather than filled by the
  collection; an op after a collection yields on the place's main OS
  thread, all as before F1. `main-place?` (`torch/runtime/main-thread.rkt`)
  asks whether green threads run on OS thread 0: Chez numbers the
  process's first OS thread 0, and only the main place runs its green
  threads there. The module finds that thread by running a green thread as
  it is instantiated, which lands on the place's main OS thread whichever
  thread instantiates it. `'own` reaper threads do not survive a place's exit on Racket CS: a
  place whose reapers park on OS semaphores crashed its parent process
  within a few exits (`application: not a procedure; given:
  [?error-value->string-handler not ready?]`), whether a plumber flush
  re-parked them on a Racket semaphore or waited for them, and
  `place-kill` raced the place's own exit the same way. A hundred places
  that load torch and make tensors exit cleanly (`race-place-test`).
  Whatever is still unreleased when a place dies leaks natively, as before.
- A run is counted after its release, so a drain polling from any thread
  never counts a run that has not released; the release path uses only
  CAS, `eq?` tables and the ledger lock.
- A `dataloader` worker sets its intra-op thread count to one with
  `tr_set_num_threads_local`, not `at::set_num_threads`. libtorch keeps the
  count per OS thread (libgomp's per-thread setting and MKL's local one),
  and `at::set_num_threads` also swaps a process-wide atomic that every
  thread which has not yet run a parallel op starts from, creates the
  process pthreadpool the first time and clears oneDNN's process-wide
  primitive cache. The local set calls `at::get_num_threads()` first, which
  runs the thread's first-use set-up, then sets OpenMP's and MKL's counts on
  that thread alone, and reads the count back through libtorch's own
  binding, so a second OpenMP runtime raises instead of setting nothing.
  It relies on the workers being `'own` threads, which never change OS
  thread, so the setting covers every op the worker runs and ends with
  it. Where `futures-enabled?` is false an `'own` thread is a coroutine on
  its place's OS thread, so the worker skips the set. A failed set is the
  worker's first batch result, cause and all.
- A thread's count is fixed when it first runs a parallel op or asks
  `num-threads`: the last `at::set_num_threads`, else `MKL_NUM_THREADS`,
  else `OMP_NUM_THREADS`, else the host's cores. An MKL build caps either
  variable at the physical cores (`mkl_get_max_threads` under
  `MKL_DYNAMIC`), so a 2-core runner reads 2 at `OMP_NUM_THREADS=3`; N5
  holds it. Code a worker runs in
  atomic mode runs on the main OS thread, at main's count.
- `release-dead-handle!` reads the handle's lifetime through `lifetimes`,
  an ordinary weak table, as the fold does: Chez keeps a weak key whose
  object is pending in a guardian, so the fold and the counters agree
  between a collection and the release that follows it (R4).

### Race harness (#40)

The tests that later legs of #168 (#255, #194) must keep green. They run
against today's code, so every result below is the baseline.

**Race points.** `race-point` (`torch/foreign/raw/race-points.rkt`) names a place between
the steps of a critical section. In production it is one `unbox` of the
`race-hook` box and a branch: about 1.5 ns on a loaded host, below the fault
latch's cost measured the same way. A test puts a procedure in the box; it
gets the point's name and a subject (a handle, a device, a thread).

| point | where | subject |
|---|---|---|
| `handle-registered` | inside the registration region, the handle just registered with its guardian | handle |
| `handles-taken` | inside the registration region, the handles of a list copied and its array freed, none registered; a hook here can only spin, not park | the handles |
| `op-returned` | the op and its registration are done, nothing accounted | handle |
| `tensor-accounted` | an op's result accounted, before the pressure check | handle |
| `entry-counted` | inside the charge region, the entry and its live bytes counted, before the CAS that publishes it | handle |
| `ledger-entry-added` | inside the charge region, between the charge and the check counters | handle |
| `account-created` | a device's first account made, before the CAS that inserts it | device |
| `gate-read` | the backstop has read its gate, before it acts | device |
| `checks-resetting` | a backstop collection has measured, before it resets the checks | device |
| `tallies-flushing` | `flush-tallies!` entered, before it walks the registry | whether it may ask `thread-dead?` |
| `tally-judged` | `flush-tallies!` or a registration's prune has judged a tally prunable or not, before it flushes it | the tally |
| `tallies-pruning` | a registration's prune entered, before it walks the registry | whether it may ask `thread-dead?` |
| `tally-moving` | a flush has taken one of a tally's pending counts and not yet added it to the shared counter | the tally |
| `young-clamped` | a gather into a tally whose tag has ended, the pending young count clamped at 0, before the new tag is published | the pending slot |
| `young-retagged` | the same gather, the new tag published, before the young bytes are added | the pending slot |
| `young-taken` | a flush has taken a slot's pending counts, before it counts the young bytes | the pending slot |
| `phantoms-applied` | the sync claim held, the pair set to its targets, before the claim is let go | the account's phantoms |
| `unaccount-entry-read` | a charge read, before the CAS that takes it | handle |
| `entry-unaccounted` | inside the unaccounting region, the CAS won | handle |
| `free-taken` | an explicit free has taken the handle, before it unaccounts | handle |
| `free-unaccounted` | an explicit free has unaccounted, before the native release | handle |
| `handle-released` | inside the release region, between the native release and the tag flip | handle |
| `free-released` | an explicit free's native release has returned | handle |
| `frees-released/batched` | a batched free's native release has returned | the handles it released |
| `ledger-entry-added/batched` | a batched gradient fetch has charged one gradient | handle |
| `finalizer-releasing` | a reaper's or a drain's release, before it unaccounts | handle |
| `generator-releasing` | a reaper's or a drain's release of a generator, before its native release | handle |
| `reaper-taken` | inside the batch region, a batch taken and the take lock released; a hook here can only spin, not park | the taking thread |
| `reaper-parking` | outside any region, before a reaper parks | the reaper thread |
| `reaper-woken` | outside any region, a reaper back from its wait, before it clears its own mark | the reaper thread |
| `drain-fenced` | the drainer has seen its fences or empty guardians | the ticket D₀ |
| `live-returned` | an unaccounting of an adopted gradient holds the ledger, its live bytes given back, before its adoption | handle |
| `adoption-returning` | an unaccounting holds the ledger, before it gives a gradient's adoption back | handle |
| `gradient-adopting` | an accounting holds the ledger, before it reads whether a gradient's bytes are adopted already | handle |
| `adoptions-forgotten` | a gradient reset or an in-place move holds the ledger, before it forgets the parameters' adoptions | the parameters |
| `move-returned` | `to!`'s native call has returned, before its status is judged | the tensor |
| `shape-read` | a shape has come back from the native tensor, before it is recorded | handle |
| `receiver-reshaped` | inside the reshape region, an in-place reshape's native call returned or failed, before the count advances; a hook here can only spin, not park | the receiver |
| `collector-claiming` | the claim read, before the CAS that takes it | whether free |
| `collector-claimed`, `collector-releasing` | the claim is held, or about to be dropped | thread |
| `failure-reading` | a failed call, before its error is read | who |
| `oom-kind-reading` | a failed call under the OOM retry, before its error kind is read | the raw procedure |
| `worker-starting` | a loader is about to start one more worker | the worker threads started so far |
| `workers-started` | a loader's workers are running, before their reaper starts | the worker threads |
| `batch-requested` | a loader has sent a batch request to its worker | the batch index |
| `batch-delivered` | a worker has put its result in the results queue | the batch index |
| `worker-serving` | a worker has started, before it sets its intra-op thread count | the worker thread |
| `results-table-read` | a put has read the results queue's table, before it writes there | the table |
| `batch-moving` | the fit moves to a batch: before the change and after each step of it | the run |
| `epoch-closing` | the fit leaves an epoch's last batch: before the change and after each step of it | the run |
| `step-marking` | an optimizer step is done: before it is counted, after, and once the batch is marked stepped | the run |
| `saved-batch-marking` | a resumed fit takes up the saved batch: before the change and after each step of it | the run |
| `loop-finishing` | a validation, test or predict loop is over: before its batches are counted, after, and once the loop is marked over | the run |
| `resume-phase` | the phase a resume goes on from: before it is set, after, and once its random state is set | the run |
| `backbone-freezing` | `backbone-finetuning` freezes its backbone: before, after the batch norms' gradients are on, after the frozen parameters' are off, and once the batch norms are in eval mode | the run |
| `weight-averaging` | the average is updated: before, after the tensors, and once the update is counted | the run |
| `weight-swapping` | the model and its average change places: before, after the tensors, and, on the way out, once the scratch is dropped | the run |
| `weight-swapped` | one tensor holds the other weights, before the rest of its storage's exchange | the run |
| `weight-kept` | one kept copy holds what its tensor held, before the rest of its storage's exchange | the run |
| `mps-probe-claimed` | the MPS probe's claim is published, before the probe runs | the probe |
| `mps-probe-settled` | the probe's outcome is stored, before its waiters are woken | the probe |
| `mps-probe-waiting` | a caller found another thread's claim, before it waits | the probe |

`batch-moving` to `weight-swapping` are raised by `with-unbroken-change`
(`torch/train/private/state.rkt`, #684): the first time with breaks as the
fit has them, then after each step of the change with breaks off, so a break
issued there lands once the change is whole.

**Tests** (`torch/tests/race-*.rkt`, helpers in `torch/tests/private/race-harness.rkt`):

- Deterministic interleavings: a gate parks thread A at a point and thread
  B runs. A point inside an atomic section or an uninterruptible region
  cannot park, and the gate says so (`'atomic`), which is the guard
  holding. Hooks run inside such regions on parallel threads, so the gate
  is a CAS on a box, an arrival is polled, and the watch counts under an
  uninterruptible lock of its own. Each case runs for ordinary
  and `#:pool 'own` threads.
- The oracle (`ledger-violations`): I1 every device's counter equals the
  fold, zero and negative counters included; I2 at most one collector holds
  the claim (counted from the claim's points); I3 no handle released twice
  and no entry unaccounted twice (counted from the release and unaccount
  points; an entry added again under its handle, as an in-place move
  does, starts a fresh count); the ledger back to its baseline after the drop; no finalizer
  failures; the fault latch clear.
- Crossing counts (`torch/tests/private/op-calls.rkt`): `crossings-of`
  counts a thunk's crossings on its own thread, and `op-calls-of` leaves
  out the accounting ones: two placement reads per `ledger-entry-added`
  that is not a batched fetch's (`ledger-entry-added/batched`), one per
  explicit free, and one per non-empty `frees-released/batched` whatever
  number of `free-released` it raised. Both, and the fault sweep's
  `faulted-at?`, skip the crossing that follows a `finalizer-releasing` or
  `generator-releasing` on the thread: an op after a collection reaps up
  to 32 dead tensors inline, and a fault injected into one of those
  releases is swallowed by the release's total catch.
  `tensor-crossings-of` and `host-read-crossings-of` count only those made
  inside a tensor constructor, and inside `item`, `tensor->vector` or
  `tensor->bytes`.
- Seeded fuzzing (`torch/tests/race-fuzz-test.rkt`): every point outside atomic mode
  yields or sleeps by a per-thread generator seeded from the run's seed and
  the thread's label. A failure prints the seed;
  `RKTORCH_RACE_SEED=n` replays that seed's decisions (the OS still
  schedules parallel threads), `RKTORCH_RACE_SEEDS=n` runs seeds 1 to n.
- Stress (`torch/tests/race-stress-test.rkt`): 2, 4, 8 and 16 parallel threads churn
  tensors, half freed explicitly, under a 256 KiB `native-memory-limit`,
  beside a trainer calling `backward!` and an adversary looping
  collections. `RKTORCH_STRESS_SECONDS` sets each phase (0.5 s by
  default); a long soak is `RKTORCH_STRESS_SECONDS=300`. To force
  preemption, run it on fewer cores than threads:
  `taskset -c 0,1 raco test torch/tests/race-stress-test.rkt`. A last
  phase runs 8 churners while the main thread loops plain foreign calls,
  yielding every 5 ms. On a loaded host set `OMP_NUM_THREADS=1`, as the
  gates do ([building](building.md#development-shells)): libtorch's OpenMP
  teams spin against the load and slow each op tenfold. One phase runs in
  a subprocess at libtorch's default thread count.
- `cpp/tests/torchrkt/threads_test.cpp`: `std::thread`s through the C API.
  Under ThreadSanitizer the shim is instrumented and libtorch is not.
  The threads tests are clean; the rest of the suite reports races only
  inside libtorch's OpenMP regions, whose libgomp barriers TSan cannot
  see, and is clean with `OMP_NUM_THREADS=1`:

  ```bash
  nix develop -c cmake -S cpp -B /tmp/tsan -G Ninja -DBUILD_TESTING=ON \
    -DCMAKE_CXX_FLAGS=-fsanitize=thread -DCMAKE_C_FLAGS=-fsanitize=thread \
    -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread \
    -DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread
  nix develop -c cmake --build /tmp/tsan --target torchrkt_tests
  OMP_NUM_THREADS=1 TSAN_OPTIONS=allocator_may_return_null=1 \
    nix develop -c /tmp/tsan/torchrkt_tests
  ```

**Known failures.** `check-known-failure` passes while a property still
fails and fails once it holds, so the leg that fixes it must turn it into
an ordinary check:

- #194: grad mode, autocast and `tr_last_error` follow the OS thread an
  op runs on. A `#:pool 'own` thread's ops run on its own, so its modes
  and errors are its own; threads of a shared parallel pool share their
  pool thread's; coroutine threads share the main OS thread, so an
  ordinary thread's modes reach every ordinary thread, and a failure
  parked before `last-failure` reads its error gets another ordinary
  thread's message or OOM kind.

**Futures and places.** A tensor op inside a future runs its raw call and
registers the handle with its guardian in the future, before the future is
touched; the future then blocks before the ledger charge, which runs when
the future is touched. A tensor sent
through a place channel arrives as a bare `cpointer` to the same handle,
with no registration and no ledger entry, while the sender's reapers still
free it; the manual says not to. `torch/tests/race-place-test.rkt` runs an op in a
future and sends a tensor through a place.

## Allocation failure

When an allocation fails and classifies as out-of-memory, the wrapper
collects, drains the reapers (`drain-reapers!`, bounded by its deadline),
and retries the call exactly once; a second failure
raises the typed `exn:fail:rktorch:oom`. Classification is by exception
type (`c10::OutOfMemoryError`, `std::bad_alloc`) plus message shape for
the allocators that only throw plain `c10::Error`: the CPU allocator's
"DefaultCPUAllocator: can't allocate memory: you tried to allocate " (or
"not enough memory" for "can't allocate memory") and the MPS allocator's
two refusals — "MPS backend out of memory (MPS allocated: " (high-water
mark) and "Invalid buffer size: " (Metal's per-buffer cap) — so an
oversized request gets the typed OOM on every backend. An argument that
quotes one of these in full, in an error that repeats it, is still taken
for out of memory. Ops that draw from the global
RNG stream, or that also update an argument (batch_norm's running
statistics), use `tensor-allocator/no-retry` — the same wrap minus the
retry, because a retried draw would advance the generator stream and
break seeded reproducibility, and a retried update would apply twice. An op with several tensor outputs (`topk`,
`sort`) reports an integer status and writes its handles through out
pointers; `tensor-allocator/outputs` runs the call and registers every
handle inside one uninterruptible region, accounts each in the
ledger, and retries the whole call on OOM exactly as the single-output
wrap does (`tensor-allocator/outputs/no-retry` omits the retry). The shim
writes no out pointer until every handle exists, so a failed call leaves
nothing to free.

An op whose list has a length only the call knows (`split-tensor`, `chunk`)
answers a new array of new handles. Inside the same region `take-handles!`
(`torch/foreign/raw/results.rkt`) copies them into a list and frees the array,
and each is registered. `tr_tensor_array_free` frees the array only, never the
tensors, and is bound without the fault latch. So the op is one counted
crossing, plus an uncounted free of the array.

No break or kill lands between the call and the registration. Two things there
could still raise, and would leak the handles not yet registered: allocating
the Racket list, and a native fault while the array is freed.

| event | result |
|---|---|
| a C++ exception | C has freed every handle it made and the array; Racket sees `#f`, and `check-outputs` raises naming the op |
| out of memory halfway | the same, then `oom-retry` collects and runs the call once more |
| a break or `kill-thread` | waits for the region, so it never lands between the call and the registration |
| no results | `'()`, which is not `#f` (`unbind-int` of shape (0 3)) |

The ledger charges each view in a list for its full extent, as it does any
view, so a many-way split can start a pressure collection early.

## Observability and control

- `native-memory-use` — the ledger fold, per device. A
  handle-attributed estimate (views double-count; ATen-internal
  allocations absent).
- `cuda-memory-stats` — the CUDA caching allocator's own
  allocated/reserved/peak numbers for this process.
- `cuda-empty-cache!` / `mps-empty-cache!` — return
  reserved-but-unused blocks to the driver; each is a no-op success
  when its backend is absent.
- `reclaim-native-memory!` — collect, drain, repeat (a bounded number
  of rounds) until the ledger stops shrinking, then empty the CUDA and
  MPS caches. For epoch boundaries and script exits.
- `tensor-free!` — deterministic release of one handle's reference
  (unsafe submodule); the buffer goes when the last sharing handle
  does.
- `finalizer-failures` — the swallowed-failure counter; nonzero means
  frees failed silently and the process should be treated as wounded.
