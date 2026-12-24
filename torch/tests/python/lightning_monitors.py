"""Lightning 2.6.5's LearningRateMonitor, ThroughputMonitor and ModelSummary, the
oracle of hparam-monitor-test.rkt, throughput-monitor-test.rkt (T4b, #647) and
model-summary-test.rkt (#648).

A learning-rate case fits one linear layer per parameter group and records each
row the monitor hands its logger: the hook it came from, the step, and the keys
and values. Its hyperparameters, options and fit carry rktorch's keyword names,
so the fixture is the input of both sides. A case with several optimizers is
manual, and steps each optimizer and then each scheduler once a batch.
A throughput case replaces the clock of lightning's monitor with one that moves
1.25 seconds in each training batch and 3 in each validation batch, and records
the rows. A summary case is the lines of ModelSummary's table without the FLOPs
column and total, at each depth. Writes torch/tests/lightning-monitors.rktd, or
the path given as the first argument; monitors-parity-test.rkt regenerates it and
compares.
"""

import json
import os
import sys

import lightning
import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ThroughputMonitor
from lightning.pytorch.callbacks import throughput_monitor as throughput_module
from lightning.pytorch.loggers.logger import Logger
from lightning.pytorch.utilities.model_summary import summarize
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "lightning-monitors.rktd")


class Symbol(str):
    pass


class Text(str):
    pass


class Clock:
    def __init__(self):
        self.now = 1000.0

    def perf_counter(self):
        return self.now


class Rows(Logger):
    def __init__(self):
        super().__init__()
        self.hook = "step"
        self.rows = []

    name = version = "rows"

    def log_hyperparams(self, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.rows.append([Symbol(self.hook), step,
                          {k: v for k, v in metrics.items() if k != "epoch"}])


class Hooked(LearningRateMonitor):
    def on_train_epoch_start(self, trainer, *args, **kwargs):
        trainer.logger.hook = "epoch"
        super().on_train_epoch_start(trainer, *args, **kwargs)
        trainer.logger.hook = "step"


def settings(group):
    options = {k.replace("-", "_"): v for k, v in group.items()}
    if "beta1" in options:
        options["betas"] = (options.pop("beta1"), 0.999)
    return options


class Scheduled(pl.LightningModule):
    def __init__(self, optimizers, schedulers=()):
        super().__init__()
        self.specs = optimizers
        self.schedules = schedulers
        self.automatic_optimization = len(optimizers) == 1
        self.layers = nn.ModuleList(nn.Linear(2, 1) for _, groups in optimizers for _ in groups)

    def loss(self, batch):
        x, y = batch
        return sum(nn.functional.mse_loss(layer(x), y) for layer in self.layers)

    def training_step(self, batch, batch_idx):
        if self.automatic_optimization:
            return self.loss(batch)
        for opt in self.optimizers():
            opt.zero_grad()
            self.manual_backward(self.loss(batch))
            opt.step()
        schedulers = self.lr_schedulers()
        for scheduler in schedulers if isinstance(schedulers, list) else [schedulers]:
            scheduler.step()

    def configure_optimizers(self):
        layers = iter(self.layers)
        optimizers = [getattr(torch.optim, name)([{"params": next(layers).parameters(),
                                                   **settings(g)} for g in groups])
                      for name, groups in self.specs]
        schedulers = [{"scheduler": torch.optim.lr_scheduler.StepLR(
                          optimizers[s["optimizer"]], step_size=s["step-size"], gamma=s["gamma"]),
                       "interval": str(s["interval"])}
                      for s in self.schedules]
        return optimizers, schedulers


class Timed(Scheduled):
    def __init__(self, clock):
        super().__init__([("SGD", [{"lr": 0.1}])])
        self.clock = clock

    def training_step(self, batch, batch_idx):
        self.clock.now += 1.25
        return super().training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        self.clock.now += 3


def loader(batches):
    return DataLoader(TensorDataset(torch.zeros(2 * batches, 2), torch.ones(2 * batches, 1)),
                      batch_size=2)


def rows_of(model, callback, fit, val=None):
    logger = Rows()
    torch.manual_seed(0)
    options = {k.replace("-", "_"): v for k, v in fit.items() if k != "batches"}
    trainer = pl.Trainer(logger=logger, callbacks=[callback], accelerator="cpu", devices=1,
                         enable_progress_bar=False, enable_model_summary=False,
                         enable_checkpointing=False, num_sanity_val_steps=0, **options)
    trainer.fit(model, loader(fit["batches"]), val)
    return logger.rows


def fit_of(epochs=2, batches=3, accumulate=1, log_every=1):
    return {"batches": batches, "max-epochs": epochs, "accumulate-grad-batches": accumulate,
            "log-every-n-steps": log_every}


def rates(optimizers, schedulers=(), interval=None, momentum=False, weight_decay=False, **fit):
    fit = fit_of(**fit)
    monitor = Hooked(logging_interval=interval, log_momentum=momentum,
                     log_weight_decay=weight_decay)
    return {"optimizers": [[Symbol(name), groups] for name, groups in optimizers],
            "schedulers": list(schedulers),
            "interval": interval and Symbol(interval),
            "momentum?": momentum, "weight-decay?": weight_decay, "fit": fit,
            "rows": rows_of(Scheduled(optimizers, schedulers), monitor, fit)}


def step_lr(interval, optimizer=0, step_size=1, gamma=0.5):
    return {"optimizer": optimizer, "step-size": step_size, "gamma": gamma,
            "interval": Symbol(interval)}


SGD = [("SGD", [{"lr": 0.1}])]
SGD_MOMENTUM = [("SGD", [{"lr": 0.1, "momentum": 0.9, "weight-decay": 0.01}])]
ADAMW_GROUPS = [("AdamW", [{"lr": 0.001, "weight-decay": 0.05, "beta1": 0.8},
                           {"lr": 0.01, "weight-decay": 0.0, "beta1": 0.9}])]
SEVERAL = [("Adam", [{"lr": 0.1, "beta1": 0.9}]), ("Adam", [{"lr": 0.2, "beta1": 0.7}]),
           ("RMSprop", [{"lr": 0.3, "momentum": 0.4}, {"lr": 0.03, "weight-decay": 0.2}])]

INTERVALS = [(None, "auto"), ("step", "step"), ("epoch", "epoch")]


def learning_rate_cases():
    cases = {}
    for interval, label in INTERVALS:
        cases["sgd-" + label] = rates(SGD, interval=interval)
        for scheduled in ("step", "epoch"):
            cases["%s-lr-%s" % (scheduled, label)] = rates(
                SGD, [step_lr(scheduled)], interval=interval)
        cases["groups-" + label] = rates(ADAMW_GROUPS, [step_lr("step", step_size=2)],
                                         interval=interval, momentum=True, weight_decay=True)
        cases["several-" + label] = rates(SEVERAL, [step_lr("step", optimizer=1)],
                                          interval=interval, momentum=True, weight_decay=True)
    cases["sgd-momentum"] = rates(SGD_MOMENTUM, momentum=True, weight_decay=True)
    cases["two-schedulers"] = rates(SGD, [step_lr("step"), step_lr("epoch", gamma=0.1)])
    cases["accumulated"] = rates(SGD, [step_lr("step")], batches=5, accumulate=2)
    cases["every-second-step"] = rates(ADAMW_GROUPS, [step_lr("step")], batches=5, log_every=2)
    cases["accumulated-every-second-step"] = rates(SGD, [step_lr("step")], batches=5,
                                                   accumulate=2, log_every=2)
    return cases


def throughput(lengths=False, validated=False, window=3, **fit):
    clock = Clock()
    throughput_module.time = clock
    fit = fit_of(**{"batches": 5, **fit})
    monitor = ThroughputMonitor(batch_size_fn=lambda batch: batch[0].size(0),
                                length_fn=(lambda batch: batch[0].numel()) if lengths else None,
                                window_size=window)
    return {"window-size": window, "lengths?": lengths, "validated?": validated, "fit": fit,
            "rows": rows_of(Timed(clock), monitor, fit, loader(2) if validated else None)}


def throughput_cases():
    return {"window-3": throughput(),
            "accumulated": throughput(accumulate=2),
            "every-second-step": throughput(log_every=2),
            "accumulated-every-second-step": throughput(accumulate=2, log_every=2),
            "lengths": throughput(lengths=True),
            "validated": throughput(validated=True),
            "window-longer-than-the-fit": throughput(window=11)}


class Scale(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight


def summarized(layers, own=()):
    model = pl.LightningModule()
    for name, layer in layers.items():
        model.add_module(name, layer)
    for name, parameter in dict(own).items():
        model.register_parameter(name, parameter)
    return model


def nested():
    return {"body": nn.Sequential(nn.Linear(4, 8),
                                  nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))),
            "head": nn.Linear(8, 1)}


def shared():
    layer = nn.Linear(4, 4)
    return {"first": layer, "body": nn.Sequential(nn.Sequential(layer), nn.Linear(4, 4)),
            "last": layer}


def shared_from_below():
    layer = nn.Linear(4, 4)
    return {"body": nn.Sequential(nn.Sequential(layer)), "last": layer}


def tied():
    embedding = nn.Embedding(6, 4)
    return {"embedding": embedding, "head": nn.Sequential(Scale(embedding.weight))}


def frozen():
    layers = nested()
    layers["body"][0].requires_grad_(False)
    return layers


def partly_eval():
    layers = nested()
    layers["body"][1].eval()
    return layers


def sized(*rows):
    return {"tables": nn.Sequential(*(nn.Embedding(n, 1) for n in rows))}


def table_lines(model, depth):
    header, *lines = str(summarize(model, max_depth=depth)).split("\n")
    cut = header.index(" | FLOPs")
    assert lines.pop().endswith("Total Flops")
    return [Text(line[:len(line) - len(header) + cut] if set(line) == {"-"}
                 else line[:cut] if " | " in line else line)
            for line in [header, *lines]]


def summary_cases():
    def at_depths(model, depths=(1, 2, -1)):
        return [[depth, table_lines(model, depth)] for depth in depths]

    layer = nn.Linear(4, 4)
    scale = nn.Parameter(torch.ones(3))
    return {"nested": at_depths(summarized(nested())),
            "shared": at_depths(summarized(shared())),
            "shared-from-below": at_depths(summarized(shared_from_below())),
            "tied": at_depths(summarized(tied())),
            "frozen": at_depths(summarized(frozen())),
            "partly-eval": at_depths(summarized(partly_eval())),
            "counts": at_depths(summarized(sized(999, 1000, 1250, 1350, 99949, 99950, 99999,
                                                 100000, 123456, 999999, 1250000)),
                                depths=(-1,)),
            "size-tie": at_depths(summarized(sized(125)), depths=(1,)),
            "own": at_depths(summarized({"layer": layer}, {"scale": scale}), depths=(1,)),
            "own-also-in-a-layer": at_depths(
                summarized({"layer": layer}, {"scale": layer.weight}), depths=(1,)),
            "own-only": at_depths(summarized({}, {"scale": scale}), depths=(1,))}


def rktd(v):
    if v is None or v is False:
        return "#f"
    if v is True:
        return "#t"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, Text):
        return json.dumps(v)
    if isinstance(v, str):
        return str(v)
    if isinstance(v, dict):
        return "#hasheq(" + " ".join("(%s . %s)" % (k, rktd(x)) for k, x in v.items()) + ")"
    return "(" + " ".join(rktd(x) for x in v) + ")"


def table(cases):
    return ("#hasheq(\n"
            + "\n".join("     (%s\n      . %s)" % (name, rktd(cases[name]))
                        for name in sorted(cases))
            + ")")


SECTIONS = {"learning-rate": learning_rate_cases, "summary": summary_cases,
            "throughput": throughput_cases}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    sections = "\n".join("        (%s\n    .\n    %s)" % (name, table(cases()))
                         for name, cases in SECTIONS.items())
    text = '#hasheq((lightning . "%s")\n%s)\n' % (lightning.__version__, sections)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
