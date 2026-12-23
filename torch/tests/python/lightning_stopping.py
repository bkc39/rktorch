"""Lightning 2.6.5's EarlyStopping, Timer and SpikeDetection, the oracle of
early-stopping-test.rkt, timer-test.rkt, spike-guard-test.rkt and
stopping-parity-test.rkt (T4a, #646).

An early-stopping case fits a two-parameter module whose nth validation logs
the nth entry of the case's scores as "score", or nothing for None, and
records the epoch, the global step, the callback's state and its state key.
Its options and its fit's carry rktorch's keyword names, so the fixture is the
input of both sides. A timer case replaces the clock of lightning's timer module with one
that moves only when a batch runs: one second for each training batch and
"validation" seconds for each validation batch. A spike case is one epoch whose
nth training step returns the nth of the case's losses, and "spike" is the batch
SpikeDetection raises at, or #f. The hook lists hold the fit
and train hooks a fit with nothing left to train still calls. Writes
torch/tests/lightning-stopping.rktd, or the path given as the first argument;
stopping-parity-test.rkt regenerates it and compares.
"""

import math
import os
import sys
import tempfile
from datetime import timedelta

import lightning
import lightning.pytorch as pl
import torch
from lightning.fabric.utilities.spike import TrainingSpikeException
from lightning.pytorch.callbacks import (Callback, EarlyStopping, ModelCheckpoint, SpikeDetection,
                                         Timer)
from lightning.pytorch.callbacks import timer as timer_module
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "lightning-stopping.rktd")

NAN = float("nan")
INF = float("inf")


class Symbol(str):
    pass


class Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


class Scripted(pl.LightningModule):
    def __init__(self, scores=(), dtype="float32", clock=None, validation=0):
        super().__init__()
        self.layer = nn.Linear(2, 1)
        self.scores = list(scores)
        self.dtype_name = dtype
        self.clock = clock
        self.validation = validation

    def on_train_batch_start(self, batch, batch_idx):
        if self.clock:
            self.clock.now += 1

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.layer(x), y)

    def validation_step(self, batch, batch_idx):
        if self.clock:
            self.clock.now += self.validation
        score = self.scores.pop(0) if self.scores else None
        if score is not None:
            self.log("score", torch.tensor(score, dtype=torch.float64)
                     if self.dtype_name == "float64" else score)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def loader(n):
    g = torch.Generator().manual_seed(n)
    xs = torch.randn(n, 2, generator=g)
    return DataLoader(TensorDataset(xs, xs.sum(1, keepdim=True)), batch_size=2)


def fitted(model, callbacks, ckpt_path=None, val=True, batches=2, **options):
    torch.manual_seed(0)
    options = {"num_sanity_val_steps": 0, **options}
    trainer = pl.Trainer(logger=False, enable_progress_bar=False, enable_model_summary=False,
                         accelerator="cpu", devices=1, callbacks=callbacks,
                         enable_checkpointing=any(isinstance(c, ModelCheckpoint)
                                                  for c in callbacks), **options)
    trainer.fit(model, loader(2 * batches), loader(2) if val else None, ckpt_path=ckpt_path)
    return trainer


def keywords(options):
    return {k.rstrip("?").replace("-", "_"): v for k, v in options.items()}


def state_of(callback):
    return {k: float(v) if isinstance(v, torch.Tensor) else v
            for k, v in callback.state_dict().items()}


def stopping(scores, options=None, dtype="float32", max_epochs=None, fit=None, extra=(),
             ckpt_path=None):
    options = options or {}
    fit = {"max-epochs": max_epochs or len(scores), **(fit or {})}
    callback = EarlyStopping("score", **keywords(options))
    row = {"scores": list(scores), "dtype": Symbol(dtype), "fit": fit,
           "options": {k: Symbol(v) if isinstance(v, str) else v for k, v in options.items()}}
    try:
        trainer = fitted(Scripted(scores, dtype), [callback, *extra], ckpt_path=ckpt_path,
                         **keywords(fit))
    except RuntimeError:
        return {**row, "raises": True}
    return {**row, "epoch": trainer.current_epoch, "step": trainer.global_step,
            "state-key": callback.state_key, "state": state_of(callback)}


FLAT = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]

EARLY_STOPPING = {
    "patience-3": lambda: stopping([0.5, 0.4, 0.45, 0.46, 0.47, 0.3]),
    "patience-1": lambda: stopping([0.5, 0.4, 0.45, 0.3], {"patience": 1}),
    "patience-0": lambda: stopping([0.5, 0.4, 0.4, 0.3], {"patience": 0}),
    "patience-runs-out-on-the-last-check": lambda: stopping([0.5, 0.6, 0.7], {"patience": 2}),
    "a-reset-count": lambda: stopping([0.5, 0.6, 0.4, 0.5, 0.5, 0.5], {"patience": 2}),
    "always-improving": lambda: stopping([0.5, 0.4, 0.3, 0.2]),
    "min-delta": lambda: stopping([0.5, 0.45, 0.35, 0.3], {"min-delta": 0.1, "patience": 2}),
    "max": lambda: stopping([0.5, 0.6, 0.55, 0.4, 0.9], {"mode": "max", "patience": 2}),
    "nan": lambda: stopping([0.5, NAN, 0.4]),
    "nan-first": lambda: stopping([NAN, 0.4]),
    "nan-unchecked": lambda: stopping([0.5, NAN, 0.4, NAN, NAN],
                                      {"check-finite?": False, "patience": 2}),
    "inf-max-unchecked": lambda: stopping([0.5, INF, INF, 1.0],
                                          {"check-finite?": False, "mode": "max", "patience": 2}),
    "stopping-threshold": lambda: stopping([0.5, 0.25, 0.125, 0.1], {"stopping-threshold": 0.25}),
    "stopping-threshold-max": lambda: stopping([0.5, 0.75, 0.9],
                                               {"stopping-threshold": 0.5, "mode": "max"}),
    "divergence-threshold": lambda: stopping([0.5, 1.0, 2.0, 0.1], {"divergence-threshold": 1.0}),
    "divergence-threshold-max": lambda: stopping([0.5, 0.25, 0.125],
                                                 {"divergence-threshold": 0.25, "mode": "max"}),
    "the-stopping-threshold-comes-first": lambda: stopping(
        [0.3], {"stopping-threshold": 0.5, "divergence-threshold": 0.2}),
    "a-small-and-a-large-score": lambda: stopping([12345678.0, 1e-05, 2.0], {"patience": 1}),
    "a-negative-best": lambda: stopping([-0.0001, 0.5], {"patience": 1}),
    "half-epoch-validation": lambda: stopping([0.5, 0.6, 0.7, 0.8], {"patience": 2}, max_epochs=2,
                                              fit={"val-check-interval": 0.5}),
    "every-second-epoch": lambda: stopping([0.5, 0.6, 0.7], {"patience": 1}, max_epochs=6,
                                           fit={"check-val-every-n-epoch": 2}),
    "stale": lambda: stopping([0.5, None, None], {"patience": 1}),
    "missing": lambda: stopping([None, None]),
    "missing-unstrict": lambda: stopping([None, None], {"strict?": False}),
}

ARITHMETIC = [
    ([0.05, 0.04], {"min-delta": 0.01}),
    ([0.07, 0.06], {"min-delta": 0.01}),
    ([0.1, 0.2], {"mode": "max", "min-delta": 0.1}),
    ([0.2, 0.3], {"mode": "max", "min-delta": 0.1}),
    ([0.3, 0.4], {"mode": "max", "min-delta": 0.1}),
    ([0.5, 0.5], {}),
    ([0.1, 0.1], {"stopping-threshold": 0.1}),
    ([0.1, 0.1], {"stopping-threshold": 0.1, "mode": "max"}),
    ([0.1, 0.1], {"divergence-threshold": 0.1}),
    ([0.7, 0.7], {"stopping-threshold": 0.7}),
    ([0.7, 0.7], {"stopping-threshold": 0.7, "mode": "max"}),
    ([0.7, 0.7], {"divergence-threshold": 0.7, "mode": "max"}),
]


def arithmetic():
    return [stopping(scores, {**options, "patience": 5}, dtype)
            for scores, options in ARITHMETIC for dtype in ("float32", "float64")]


def resumed(scores, options, later_scores, later_options=None):
    """A fit that stops early and saves at the stop, and the fit resumed from that file."""
    epochs = len(scores) + len(later_scores)
    with tempfile.TemporaryDirectory() as root:
        saver = ModelCheckpoint(dirpath=root)
        first = stopping(scores, options, max_epochs=epochs, extra=[saver])
        second = stopping(later_scores, later_options or options, max_epochs=epochs,
                          ckpt_path=saver.best_model_path)
    return {"first": first, "second": second}


RESUMED = {
    "flat": lambda: resumed([0.5, 0.5, 0.5, 0.5], {"patience": 2}, [0.5, 0.5, 0.5]),
    "improving": lambda: resumed([0.5, 0.5, 0.5, 0.5], {"patience": 2}, [0.4, 0.3, 0.3, 0.2]),
    "patience": lambda: resumed([0.5, 0.5, 0.5, 0.5], {"patience": 2}, FLAT, {"patience": 5}),
}


def timed(duration, interval="step", batches=4, epochs=3, accumulate=1, validation=0, sanity=0,
          ckpt_path=None, extra=()):
    clock = Clock()
    timer_module.time = clock
    callback = Timer(duration=duration if duration is None or isinstance(duration, str)
                     else timedelta(seconds=duration), interval=interval, verbose=False)
    trainer = fitted(Scripted(clock=clock, validation=validation), [callback, *extra],
                     ckpt_path=ckpt_path, val=validation > 0, batches=batches, max_epochs=epochs,
                     accumulate_grad_batches=accumulate, num_sanity_val_steps=sanity)
    return {"duration": duration, "interval": Symbol(interval), "batches": batches,
            "max-epochs": epochs, "accumulate": accumulate, "validation": validation,
            "sanity": sanity, "epoch": trainer.current_epoch, "step": trainer.global_step,
            "elapsed": callback.time_elapsed(), "remaining": callback.time_remaining(),
            "state-key": callback.state_key}


def timer_cases():
    rows = [timed(duration, interval)
            for interval in ("step", "epoch")
            for duration in (0, 1, 2.5, 4, 5, "00:00:00:06", 12, "01:00:00:00", None)]
    rows += [timed(duration, accumulate=2) for duration in (1, 3, 4)]
    rows += [timed(duration, interval, validation=3, sanity=1)
             for interval in ("step", "epoch") for duration in (4, 7, 12, 100)]
    return rows


def timer_resumed(first, second):
    with tempfile.TemporaryDirectory() as root:
        saver = ModelCheckpoint(dirpath=root)
        before = timed(**first, extra=[saver])
        after = timed(**second, ckpt_path=saver.best_model_path)
    return {"first": before, "second": after}


TIMER_RESUMED = {
    "carried": lambda: timer_resumed({"duration": 6, "epochs": 1}, {"duration": 6}),
    "carried-epoch": lambda: timer_resumed({"duration": 6, "epochs": 1},
                                           {"duration": 6, "interval": "epoch", "epochs": 5}),
    "spent": lambda: timer_resumed({"duration": 4, "epochs": 1}, {"duration": 4}),
}


class Spiking(Scripted):
    def __init__(self, losses):
        super().__init__()
        self.losses = losses

    def training_step(self, batch, batch_idx):
        x, _ = batch
        return 0.0 * self.layer(x).sum() + self.losses[batch_idx]


SPIKE_KEYWORDS = {"check-finite?": "finite_only"}


def spiking(losses, **options):
    """The batch at which SpikeDetection raises on these losses, under rktorch's option names."""
    options = {k.replace("_", "-") + ("?" if k == "check_finite" else ""): v
               for k, v in options.items()}
    with tempfile.TemporaryDirectory() as root:
        callback = SpikeDetection(exclude_batches_path=root, **{
            SPIKE_KEYWORDS.get(k, k): v for k, v in options.items()})
        try:
            fitted(Spiking(losses), [callback], val=False, batches=len(losses), max_epochs=1)
        except TrainingSpikeException:
            pass
    return {"losses": losses,
            "options": {k: Symbol(v) if isinstance(v, str) else v for k, v in options.items()},
            "spike": callback.bad_batches[-1] if callback.bad_batches else None}


def spike_cases():
    rows = [
        spiking([1.0, 1.0, 2.9, 1.0]),
        spiking([1.0, 1.0, 3.1, 1.0]),
        spiking([1.0, 3.0]),
        spiking([1.0, 1.0, NAN, 1.0]),
        spiking([1.0, INF]),
        spiking([1.0, -INF]),
        spiking([1.0, NAN, 5.0], check_finite=False),
        spiking([1.0, -INF, 5.0], check_finite=False),
        spiking([1.0, INF], check_finite=False),
        spiking([1.0, NAN], check_finite=False, rtol=None),
        spiking([8.0, 4.0, 2.0, 1.0, 0.5]),
        spiking([8.0, 1.0, 5.0, 20.0]),
        spiking([10.0, 1.0, 9.0, 30.0], rtol=0.5),
        spiking([1.0, 2.0, 0.1, -2.0], mode="max"),
        spiking([1.0, 1.5, -0.4, -1.5], mode="max", rtol=1.0),
        spiking([1.0, 1.25, 1.5, 4.0], atol=2.0),
        spiking([1.0, 1.25, 1.5, 4.0], atol=2.0, rtol=None),
        spiking([1.0, 3.0], atol=2.0, rtol=None),
        spiking([0.1, 0.4, 5.0], atol=1.0),
        spiking([1.0, 1.0, 1.1], rtol=None),
        spiking([1.0, 0.5, 0.5, 2.0], rtol=0.0),
        spiking([1.0, 50.0, 50.0, 50.0, 500.0], warmup=3),
        spiking([1.0, 9.0], warmup=0),
        spiking([1.0, 2.0, 4.0, 8.0, 16.0, 48.0], window=1),
        spiking([1.0, 2.0, 4.0, 8.0, 16.0, 48.0], window=2),
        spiking([1.0, 2.0, 4.0, 8.0, 16.0, 48.0], window=3),
        spiking([-1.0, -0.5, 1.0, 3.0]),
    ]
    return rows + [spiking([x, x, y], **options)
                   for x, y in ((0.1, 0.2), (0.1, 0.3), (0.2, 0.6), (0.7, 1.4), (0.3, 0.9))
                   for options in ({"rtol": 1.0}, {"rtol": 2.0}, {"rtol": None, "atol": 0.1},
                                   {"rtol": None, "atol": 0.7}, {"rtol": 0.7})]


class HookNames(Callback):
    def __init__(self):
        self.names = []


def noting(name):
    def hook(self, *args, **kwargs):
        self.names.append(Symbol(name.replace("_", "-")))
    return hook


for name in ("on_fit_start", "on_train_start", "on_train_epoch_start", "on_train_batch_start",
             "on_train_end", "on_fit_end"):
    setattr(HookNames, name, noting(name))


def nothing_left(first, second, **trainer_options):
    """The hooks of a fit resumed with nothing left to train."""
    hooks = HookNames()
    with tempfile.TemporaryDirectory() as root:
        saver = ModelCheckpoint(dirpath=root)
        fitted(Scripted(), [*first(), saver], val=False, **trainer_options)
        fitted(Scripted(), [*second(), hooks], val=False, ckpt_path=saver.best_model_path,
               **trainer_options)
    return hooks.names


def spent_timer():
    timer_module.time = Clock()
    return [Timer(duration=timedelta(seconds=0), verbose=False)]


class Stopper(Callback):
    def on_fit_start(self, trainer, pl_module):
        trainer.should_stop = True


NOTHING_LEFT = {
    "at-max-epochs": lambda: nothing_left(list, list, max_epochs=2),
    "at-max-steps": lambda: nothing_left(list, list, max_steps=2),
    "spent-timer": lambda: nothing_left(list, spent_timer, max_epochs=2),
    "stopped-in-on-fit-start": lambda: nothing_left(list, lambda: [Stopper()], max_epochs=2),
}


def rktd(v):
    if v is None or v is False:
        return "#f"
    if v is True:
        return "#t"
    if isinstance(v, int):
        return repr(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "+nan.0"
        if math.isinf(v):
            return "+inf.0" if v > 0 else "-inf.0"
        return repr(v)
    if isinstance(v, Symbol):
        return str(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, dict):
        strings = any("_" in k for k in v)
        return ("#hash(" if strings else "#hasheq(") + " ".join(
            "(" + ('"%s"' % k if strings else k) + " . " + rktd(x) + ")"
            for k, x in v.items()) + ")"
    return "(" + " ".join(rktd(x) for x in v) + ")"


def table(cases):
    return ("#hasheq(\n"
            + "\n".join("     (%s\n      . %s)" % (name, rktd(cases[name]()))
                        for name in sorted(cases))
            + ")")


def rows(records):
    return "(\n" + "\n".join("     " + rktd(r) for r in records) + ")"


SECTIONS = {
    "early-stopping": lambda: table(EARLY_STOPPING),
    "early-stopping-arithmetic": lambda: rows(arithmetic()),
    "early-stopping-resumed": lambda: table(RESUMED),
    "timer": lambda: rows(timer_cases()),
    "timer-resumed": lambda: table(TIMER_RESUMED),
    "spike": lambda: rows(spike_cases()),
    "nothing-left": lambda: table(NOTHING_LEFT),
}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    sections = "\n".join("        (%s\n    .\n    %s)" % (name, section())
                         for name, section in SECTIONS.items())
    text = "#hasheq((lightning . %s)\n%s)\n" % (rktd(lightning.__version__), sections)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
