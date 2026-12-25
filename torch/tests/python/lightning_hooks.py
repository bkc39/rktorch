"""Lightning 2.6.5's hook order, the oracle of trainer-hook-order-test.rkt.

Records every hook a LightningModule and a Callback can override, in the order
Lightning calls them, for the scenarios LO-1..LO-8 of the T0 spec (#383)
and for fits that skip a window by a None loss or an optimizer_step that does
not step (#446), dumps _FxValidator.functions, and records the step each
logger row is labelled with in fits that skip a window (#445), and records
trainer.estimated_stepping_batches, max_epochs and max_steps as
configure_optimizers reads them for a table of fit options (G2-L11 of the T2
spec, #385, and #656), and the fits of G3-L17,
L19 and L22: a GradientAccumulationScheduler, manual optimization over two
optimizers, and bf16-mixed precision, and the logged rows of manual fits
that step two optimizers or none each batch, and the T3 spec's (#386)
checkpoint scenarios: a fit that saves at every epoch end, fits resumed from
an epoch-end and a mid-epoch checkpoint, and a test from a checkpoint, and
#663's validate runs: plain, from a checkpoint, and its logged rows. Writes
torch/tests/lightning-hooks.rktd, or the path given as the first argument;
lightning-hooks-parity-test.rkt regenerates it and compares.

Each event is (name epoch global-step batch-idx lr): the raw Lightning name
(Callback.<hook> for the callback), trainer.current_epoch,
trainer.global_step, the hook's own batch_idx argument (#f when it takes
none) and the first parameter group's learning rate (#f before
configure_optimizers and outside fit). Each logged row is (step (key ...)):
the step log_metrics received and the row's keys, sorted.
"""

import inspect
import os
import sys
import tempfile

import lightning
import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import (
    Callback, GradientAccumulationScheduler, ModelCheckpoint,
)
from lightning.pytorch.core.hooks import CheckpointHooks, DataHooks, ModelHooks
from lightning.pytorch.loggers.logger import Logger
from lightning.pytorch.trainer.connectors.logger_connector.fx_validator import (
    _FxValidator,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "lightning-hooks.rktd")

MODULE_METHODS = [
    "training_step", "validation_step", "test_step", "predict_step",
    "configure_optimizers", "configure_callbacks", "optimizer_step",
    "optimizer_zero_grad", "backward", "lr_scheduler_step",
    "configure_gradient_clipping", "clip_gradients", "forward",
]


def public_hooks(*classes):
    names = []
    for cls in classes:
        for name, value in vars(cls).items():
            if (inspect.isfunction(value) and not name.startswith("_")
                    and not name.endswith("_dataloader")
                    and name != "configure_sharded_model"
                    and name not in names):
                names.append(name)
    return names


MODULE_HOOKS = public_hooks(ModelHooks, DataHooks, CheckpointHooks) + [
    m for m in MODULE_METHODS
    if m not in public_hooks(ModelHooks, DataHooks, CheckpointHooks)]
CALLBACK_HOOKS = public_hooks(Callback)


class Scenario:
    def __init__(self, skip_epoch=None, fail_at=None, stop_at=None,
                 step_scheduler=False, skip_loss=None, skip_step=None):
        self.skip_epoch = skip_epoch
        self.skip_loss = skip_loss
        self.skip_step = skip_step
        self.fail_at = fail_at
        self.stop_at = stop_at
        self.step_scheduler = step_scheduler
        self.trainer = None
        self.events = []


class Failure(Exception):
    pass


class Symbol(str):
    pass


def current_lr(trainer):
    if not trainer.optimizers:
        return None
    return trainer.optimizers[0].param_groups[0]["lr"]


def record(scenario, name, base, args, kwargs):
    bound = inspect.signature(base).bind(None, *args, **kwargs).arguments
    trainer = scenario.trainer
    scenario.events.append((Symbol(name), trainer.current_epoch, trainer.global_step,
                            bound.get("batch_idx"), current_lr(trainer)))


class Base(pl.LightningModule):
    def __init__(self, scenario):
        super().__init__()
        self.scenario = scenario
        self.layer = nn.Linear(2, 1)

    def forward(self, x):
        return self.layer(x)

    def at(self, place, batch_idx):
        here = (self.current_epoch, batch_idx)
        return place == "every" or place == here or (
            isinstance(place, list) and here in place)

    def training_step(self, batch, batch_idx):
        if self.at(self.scenario.fail_at, batch_idx):
            raise Failure("training-step")
        if self.at(self.scenario.stop_at, batch_idx):
            self.trainer.should_stop = True
        if self.at(self.scenario.skip_loss, batch_idx):
            return None
        x, y = batch
        return nn.functional.mse_loss(self(x), y)

    def optimizer_step(self, epoch, batch_idx, optimizer,
                       optimizer_closure=None):
        if self.at(self.scenario.skip_step, batch_idx):
            optimizer_closure()
        else:
            optimizer.step(closure=optimizer_closure)

    def validation_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self(x), y)

    def test_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self(x), y)

    def predict_step(self, batch, batch_idx):
        x, _ = batch
        return self(x)

    def on_train_batch_start(self, batch, batch_idx):
        if self.at(self.scenario.skip_epoch, batch_idx):
            return -1
        return None

    def configure_optimizers(self):
        opt = torch.optim.SGD(self.parameters(), lr=0.1)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        if self.scenario.step_scheduler:
            return {"optimizer": opt,
                    "lr_scheduler": {"scheduler": sched, "interval": "step"}}
        return {"optimizer": opt, "lr_scheduler": sched}


def recording(cls, names, prefix):
    def wrap(name):
        base = getattr(cls, name)

        def hook(self, *args, **kwargs):
            record(self.scenario, prefix + name, base, args, kwargs)
            return base(self, *args, **kwargs)
        return hook
    return type("Recording" + cls.__name__, (cls,),
                {name: wrap(name) for name in names})


class RecorderCallback(Callback):
    def __init__(self, scenario):
        self.scenario = scenario

    def state_dict(self):
        return {"n": len(self.scenario.events)}


class ManualBase(Base):
    """Manual optimization over two SGDs on the same layer. Lightning's
    LightningOptimizer.zero_grad runs no hook; the zero_grad marker records
    where the step calls it, for rktorch's D7."""

    def __init__(self, scenario):
        super().__init__(scenario)
        self.automatic_optimization = False

    def training_step(self, batch, batch_idx):
        x, y = batch
        for opt in self.optimizers():
            trainer = self.scenario.trainer
            self.scenario.events.append((Symbol("zero_grad"), trainer.current_epoch,
                                         trainer.global_step, None, current_lr(trainer)))
            opt.zero_grad()
            self.manual_backward(nn.functional.mse_loss(self(x), y))
            opt.step()

    def configure_optimizers(self):
        return [torch.optim.SGD(self.layer.parameters(), lr=0.1),
                torch.optim.SGD(self.layer.parameters(), lr=0.1)]


Recorder = recording(Base, MODULE_HOOKS, "")
ManualRecorder = recording(ManualBase, MODULE_HOOKS, "")
Recorded = recording(RecorderCallback, CALLBACK_HOOKS, "Callback.")


def loader(n):
    g = torch.Generator().manual_seed(n)
    xs = torch.randn(n, 2, generator=g)
    return DataLoader(TensorDataset(xs, xs.sum(1, keepdim=True)), batch_size=2)


def trainer(callbacks, logger=False, enable_checkpointing=False, **kwargs):
    options = {"max_epochs": 2, "num_sanity_val_steps": 1}
    options.update(kwargs)
    return pl.Trainer(enable_checkpointing=enable_checkpointing, logger=logger,
                      enable_progress_bar=False, enable_model_summary=False,
                      accelerator="cpu", devices=1,
                      callbacks=callbacks, **options)


def run(entry, scenario_kwargs=None, train=6, trainer_kwargs=None,
        callbacks=(), module=Recorder, ckpt_path=None):
    torch.manual_seed(0)
    scenario = Scenario(**(scenario_kwargs or {}))
    model = module(scenario)
    t = trainer([Recorded(scenario), *callbacks], **(trainer_kwargs or {}))
    scenario.trainer = t
    try:
        if entry == "fit":
            t.fit(model, loader(train), loader(4), ckpt_path=ckpt_path)
        elif entry == "validate":
            t.validate(model, loader(4), verbose=False, ckpt_path=ckpt_path)
        elif entry == "test":
            t.test(model, loader(4), verbose=False, ckpt_path=ckpt_path)
        else:
            t.predict(model, loader(4))
    except Failure:
        pass
    return scenario.events


CHECKPOINTS = {"root": None}


def every_checkpoint(dirpath, **kwargs):
    return ModelCheckpoint(dirpath=dirpath, save_top_k=-1, **kwargs)


def checkpointed(name, max_epochs=2, ckpt_path=None, **checkpoint_kwargs):
    dirpath = os.path.join(CHECKPOINTS["root"], name)
    return run("fit", callbacks=[every_checkpoint(dirpath, **checkpoint_kwargs)],
               trainer_kwargs={"enable_checkpointing": True, "max_epochs": max_epochs},
               ckpt_path=ckpt_path and os.path.join(dirpath, ckpt_path))


def saved(name, **checkpoint_kwargs):
    """The directory of an unrecorded fit that saved every checkpoint."""
    dirpath = os.path.join(CHECKPOINTS["root"], name)
    if not os.path.isdir(dirpath):
        checkpointed(name, **checkpoint_kwargs)
    return dirpath


def resumed(name, ckpt, max_epochs=2, **checkpoint_kwargs):
    saved(name, **checkpoint_kwargs)
    return checkpointed(name, max_epochs=max_epochs, ckpt_path=ckpt, **checkpoint_kwargs)


SCENARIOS = {
    "fit-val": lambda: run("fit"),
    "accumulate": lambda: run(
        "fit", {"step_scheduler": True}, train=10,
        trainer_kwargs={"accumulate_grad_batches": 2}),
    "skip-epoch": lambda: run("fit", {"skip_epoch": (0, 1)}),
    "exception": lambda: run("fit", {"fail_at": (0, 1)}),
    "request-stop": lambda: run("fit", {"stop_at": (0, 1)}),
    "val-check-interval": lambda: run(
        "fit", train=10, trainer_kwargs={"val_check_interval": 2}),
    "skip-loss": lambda: run("fit", {"skip_loss": (0, 1)}),
    "skip-step": lambda: run("fit", {"skip_step": (0, 1)}),
    "skip-loss-accumulate": lambda: run(
        "fit", {"skip_loss": (0, 0), "step_scheduler": True}, train=10,
        trainer_kwargs={"accumulate_grad_batches": 2}),
    "skip-loss-end-accumulate": lambda: run(
        "fit", {"skip_loss": (0, 1), "step_scheduler": True}, train=10,
        trainer_kwargs={"accumulate_grad_batches": 2}),
    "skip-loss-last-accumulate": lambda: run(
        "fit", {"skip_loss": (0, 4), "step_scheduler": True}, train=10,
        trainer_kwargs={"accumulate_grad_batches": 2}),
    "skip-window-accumulate": lambda: run(
        "fit", {"skip_loss": [(0, 0), (0, 1)], "step_scheduler": True},
        train=10, trainer_kwargs={"accumulate_grad_batches": 2}),
    "skip-step-accumulate": lambda: run(
        "fit", {"skip_step": (0, 1), "step_scheduler": True}, train=10,
        trainer_kwargs={"accumulate_grad_batches": 2}),
    "skip-every-max-steps": lambda: run(
        "fit", {"skip_loss": "every"},
        trainer_kwargs={"max_epochs": -1, "max_steps": 4}),
    "accumulate-scheduler": lambda: run(
        "fit", train=10,
        callbacks=[GradientAccumulationScheduler({0: 1, 1: 2})]),
    "manual": lambda: run("fit", module=ManualRecorder),
    "bf16-mixed": lambda: run("fit", trainer_kwargs={"precision": "bf16-mixed"}),
    "test": lambda: run("test"),
    "predict": lambda: run("predict"),
    "save": lambda: checkpointed("save"),
    "save-resume": lambda: resumed("epochs", "epoch=1-step=6.ckpt", max_epochs=4),
    "save-resume-mid": lambda: resumed("steps", "epoch=0-step=2.ckpt",
                                       every_n_train_steps=2),
    "test-ckpt": lambda: run(
        "test", ckpt_path=os.path.join(saved("epochs"), "epoch=1-step=6.ckpt")),
    "validate": lambda: run("validate"),
    "validate-ckpt": lambda: run("validate", ckpt_path=os.path.join(
        saved("epochs"), "epoch=1-step=6.ckpt")),
}


class Rows(Logger):
    def __init__(self):
        super().__init__()
        self.rows = []

    @property
    def name(self):
        return "rows"

    @property
    def version(self):
        return 0

    def log_hyperparams(self, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.rows.append((step, [Symbol(k) for k in sorted(metrics)]))


class Logged(Base):
    def training_step(self, batch, batch_idx):
        self.log("tl", 1.0, on_step=True, on_epoch=True)
        return super().training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        self.log("vl", 2.0)
        return super().validation_step(batch, batch_idx)


class ManualLogged(Logged):
    """Manual optimization stepping the first `steps` of two SGDs each batch."""

    def __init__(self, scenario, steps):
        super().__init__(scenario)
        self.automatic_optimization = False
        self.steps = steps

    def training_step(self, batch, batch_idx):
        self.log("tl", 1.0, on_step=True, on_epoch=True)
        x, y = batch
        for opt in self.optimizers()[:self.steps]:
            opt.zero_grad()
            self.manual_backward(nn.functional.mse_loss(self(x), y))
            opt.step()

    def configure_optimizers(self):
        return [torch.optim.SGD(self.layer.parameters(), lr=0.1),
                torch.optim.SGD(self.layer.parameters(), lr=0.1)]


def logged(scenario_kwargs, train=6, accumulate=1, log_every=1, module=Logged):
    torch.manual_seed(0)
    rows = Rows()
    t = trainer([], logger=rows, log_every_n_steps=log_every,
                accumulate_grad_batches=accumulate)
    t.fit(module(Scenario(**scenario_kwargs)), loader(train), loader(4))
    return rows.rows


class ValidationLogged(Logged):
    def validation_step(self, batch, batch_idx):
        self.log("both", 0.5, on_step=True, on_epoch=True)
        return super().validation_step(batch, batch_idx)


def logged_validate():
    torch.manual_seed(0)
    rows = Rows()
    trainer([], logger=rows).validate(ValidationLogged(Scenario()), loader(4),
                                      verbose=False)
    return rows.rows


def manual(steps):
    return lambda scenario: ManualLogged(scenario, steps)


LOGGED = {
    "skip-loss": lambda: logged({"skip_loss": (0, 1)}),
    "skip-step": lambda: logged({"skip_step": (0, 1)}),
    "skip-loss-accumulate": lambda: logged(
        {"skip_loss": (0, 1)}, train=10, accumulate=2),
    "skip-loss-log-every-2": lambda: logged(
        {"skip_loss": (0, 1)}, log_every=2),
    "manual": lambda: logged({}, module=manual(2)),
    "manual-log-every-4": lambda: logged({}, log_every=4, module=manual(2)),
    "manual-no-steps": lambda: logged({}, module=manual(0)),
    "validate": logged_validate,
}


class Stepping(Base):
    def configure_optimizers(self):
        t = self.trainer
        self.scenario.events.append({"estimated": t.estimated_stepping_batches,
                                     "max-epochs-read": t.max_epochs,
                                     "max-steps-read": t.max_steps})
        return torch.optim.SGD(self.parameters(), lr=0.1)


STEPPING = [
    {"train": 5, "accumulate": 1, "limit": 1.0, "max-epochs": 2},
    {"train": 5, "accumulate": 2, "limit": 1.0, "max-epochs": 3},
    {"train": 5, "accumulate": 3, "limit": 1.0, "max-epochs": 2,
     "max-steps": 3},
    {"train": 6, "accumulate": 1, "limit": 0.5, "max-epochs": 2},
    {"train": 6, "accumulate": 4, "limit": 4, "max-epochs": 1},
    {"train": 3, "accumulate": 5, "limit": 1.0, "max-epochs": 2},
    {"train": 4, "accumulate": 1, "limit": 1.0, "max-steps": 7},
    {"train": 5, "accumulate": 2, "limit": 1.0, "fast-dev-run": 3},
    {"train": 2, "accumulate": 1, "limit": 1.0, "fast-dev-run": 5},
    {"train": 4, "accumulate": 1, "limit": 1.0, "fast-dev-run": True},
]


def estimated(row):
    torch.manual_seed(0)
    scenario = Scenario()
    t = trainer([], max_epochs=row.get("max-epochs"),
                max_steps=row.get("max-steps", -1),
                accumulate_grad_batches=row["accumulate"],
                limit_train_batches=row["limit"],
                fast_dev_run=row.get("fast-dev-run", False))
    t.fit(Stepping(scenario), loader(2 * row["train"]))
    [read] = scenario.events
    return {**row, **read}


def rktd(v):
    if v is None or v is False:
        return "#f"
    if v is True:
        return "#t"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, Symbol):
        return str(v)
    if isinstance(v, str):
        return '"' + v + '"'
    return "(" + " ".join(rktd(x) for x in v) + ")"


def permissions():
    out = []
    for name in sorted(_FxValidator.functions):
        opts = _FxValidator.functions[name]
        value = "#f" if opts is None else rktd(
            (opts["allowed_on_step"], opts["allowed_on_epoch"],
             opts["default_on_step"], opts["default_on_epoch"]))
        out.append("   (%s . %s)" % (name, value))
    return "\n".join(out)


def stepping_text():
    rows = []
    for row in STEPPING:
        fields = " ".join("(%s . %s)" % (k, rktd(v))
                          for k, v in estimated(row).items())
        rows.append("     #hasheq(" + fields + ")")
    return "\n".join(rows)


def scenario_text(name, events):
    rows = "\n".join("     " + rktd(e) for e in events)
    return "   (%s\n    .\n    (\n%s))" % (name, rows)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    with tempfile.TemporaryDirectory() as root:
        CHECKPOINTS["root"] = root
        scenarios = "\n".join(scenario_text(name, SCENARIOS[name]())
                              for name in sorted(SCENARIOS))
    rows = "\n".join(scenario_text(name, LOGGED[name]())
                     for name in sorted(LOGGED))
    text = ("#hasheq((lightning . %s)\n"
            "        (torch . %s)\n"
            "        (log-permissions\n         .\n         #hasheq(\n%s))\n"
            "        (logged-steps\n         .\n         #hasheq(\n%s))\n"
            "        (scenarios\n         .\n         #hasheq(\n%s))\n"
            "        (stepping\n         .\n         (\n%s)))\n") % (
        rktd(lightning.__version__), rktd(torch.__version__.split("+")[0]),
        permissions(), rows, scenarios, stepping_text())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
