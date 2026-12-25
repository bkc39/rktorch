"""Lightning 2.6.5's EMAWeightAveraging and BackboneFinetuning, the oracles of
ema-weight-averaging-test.rkt, backbone-finetuning-parity-test.rkt and
weights-parity-test.rkt (#648).

Each averaging case fits a batch norm and a linear layer from fixed weights on fixed
data. After every training batch it records the global step, the number of
updates, the training weights and, once there is one, the average. It also
records the callback's state, the averaging_state keys of a checkpoint saved
at the end of the last epoch and the weights the fit ends with. The options
carry rktorch's keyword names, so the fixture is the input of both sides.
num_batches_tracked is left out: Lightning averages and truncates it.

Each finetuning case fits a backbone (a linear layer and a batch norm) and a
head, `fits` times with one callback. At every epoch's start, after the
callback, it records the epoch, each group's rate and parameter names, the names
that require a gradient and the callback's previous rate; then the names that
require a gradient after the last fit and the weights it ends with. `factors` is
lambda_func as a table over its argument. The adam case has a large eps: a bias
before a batch norm has no gradient but rounding error, which the default eps
turns into whole steps that differ by platform. Writes
torch/tests/lightning-weights.rktd, or the path given as the first argument;
weights-parity-test.rkt regenerates it and compares.
"""

import logging
import os
import sys
import tempfile
import warnings

import lightning
import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import BackboneFinetuning, Callback, EMAWeightAveraging
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "lightning-weights.rktd")

NAMES = ("net.0.weight", "net.0.bias", "net.0.running_mean", "net.0.running_var",
         "net.1.weight", "net.1.bias")


class Fixed(pl.LightningModule):
    def __init__(self, skip_step=None):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 1))
        self.skip_step = skip_step
        with torch.no_grad():
            self.net[1].weight.copy_(torch.tensor([[0.5, -0.25]]))
            self.net[1].bias.fill_(0.125)

    def loss(self, batch):
        x, y = batch
        return nn.functional.mse_loss(self.net(x), y)

    def training_step(self, batch, batch_idx):
        return self.loss(batch)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        if self.skip_step == [epoch, batch_idx]:
            optimizer_closure()
        else:
            optimizer.step(closure=optimizer_closure)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


class Manual(Fixed):
    def __init__(self, skip_step=None):
        super().__init__(skip_step)
        self.automatic_optimization = False

    def training_step(self, batch, batch_idx):
        for opt in self.optimizers():
            opt.zero_grad()
            self.manual_backward(self.loss(batch))
            opt.step()

    def optimizer_step(self, *args, **kwargs):
        raise AssertionError("manual optimization calls no optimizer_step")

    def configure_optimizers(self):
        return [torch.optim.SGD(self.parameters(), lr=lr) for lr in (0.1, 0.05)]


def loader(batches, size=2):
    xs = torch.arange(2 * size * batches, dtype=torch.float32).reshape(size * batches, 2)
    xs = torch.sin(xs * xs + 1.0)
    return DataLoader(TensorDataset(xs, xs[:, :1] - 2 * xs[:, 1:]), batch_size=size)


def flat(state):
    return [state[name].reshape(-1).tolist() for name in NAMES]


class Noting(Callback):
    def __init__(self, averaging):
        self.averaging = averaging
        self.rows = []

    def on_train_batch_end(self, trainer, module, *args):
        average = self.averaging._average_model
        n = int(average.n_averaged)
        self.rows.append([trainer.global_step, n, flat(module.state_dict()),
                          flat(average.module.state_dict()) if n else None])


def averaged(batches=4, accumulate=1, manual=False, skip_step=None, **options):
    options = {"decay": 0.75, **options}
    averaging = EMAWeightAveraging(**options)
    noting = Noting(averaging)
    module = (Manual if manual else Fixed)(skip_step)
    trainer = pl.Trainer(max_epochs=2, logger=False, enable_progress_bar=False,
                         enable_model_summary=False, enable_checkpointing=False,
                         accelerator="cpu", devices=1, accumulate_grad_batches=accumulate,
                         callbacks=[averaging, noting])
    trainer.fit(module, loader(batches))
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "end.ckpt")
        trainer.save_checkpoint(path)
        saved = torch.load(path, weights_only=False)
    return {"batches": batches, "accumulate": accumulate, "manual": manual,
            "skip-step": skip_step,
            "options": {rktorch_name(k): v for k, v in options.items()},
            "rows": noting.rows, "final": flat(module.state_dict()),
            "state-key": averaging.state_key, "state": averaging.state_dict(),
            "averaging-keys": sorted(saved["averaging_state"]),
            "model-keys": sorted(k for k in ("state_dict", "current_model_state") if k in saved)}


class Finetuned(pl.LightningModule):
    def __init__(self, optimizer, settings, step, head_only, frozen):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        self.head = nn.Linear(2, 1)
        self.optimizer, self.settings = optimizer, settings
        self.step, self.head_only = step, head_only
        with torch.no_grad():
            self.backbone[0].weight.copy_(torch.tensor([[0.5, -0.25], [0.75, 1.0]]))
            self.backbone[0].bias.copy_(torch.tensor([0.125, -0.5]))
            self.head.weight.copy_(torch.tensor([[1.0, -0.5]]))
            self.head.bias.fill_(0.25)
        for name, p in self.named_parameters():
            p.requires_grad_(name not in frozen)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.head(self.backbone(x)), y)

    def configure_optimizers(self):
        params = (self.head.parameters() if self.head_only
                  else [p for p in self.parameters() if p.requires_grad])
        make = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[self.optimizer]
        opt = make(params, lr=0.1, **self.settings)
        if self.step is None:
            return opt
        size, gamma = self.step
        return [opt], [torch.optim.lr_scheduler.StepLR(opt, size, gamma)]


def trainable(module):
    return [name for name, p in module.named_parameters() if p.requires_grad]


class NotingGroups(Callback):
    def __init__(self, finetuning):
        self.finetuning = finetuning
        self.rows = []

    def on_train_epoch_start(self, trainer, module):
        names = {p: name for name, p in module.named_parameters()}
        groups = trainer.optimizers[0].param_groups
        self.rows.append([trainer.current_epoch, [g["lr"] for g in groups],
                          [[names[p] for p in g["params"]] for g in groups],
                          trainable(module), self.finetuning.previous_backbone_lr])


def finetuned(epochs=5, fits=1, optimizer="sgd", step=None, head_only=False, frozen=(),
              factors=None, rows=2, eps=None, **options):
    options = {"unfreeze_backbone_at_epoch": 1, **options}
    settings = {} if eps is None else {"eps": eps}
    table = {} if factors is None else {"lambda_func": lambda epoch: factors[epoch]}
    finetuning = BackboneFinetuning(**options, **table)
    noting = NotingGroups(finetuning)
    module = Finetuned(optimizer, settings, step, head_only, frozen)
    for _ in range(fits):
        trainer = pl.Trainer(max_epochs=epochs, logger=False, enable_progress_bar=False,
                             enable_model_summary=False, enable_checkpointing=False,
                             accelerator="cpu", devices=1, callbacks=[finetuning, noting])
        trainer.fit(module, loader(3, rows))
    state = module.state_dict()
    return {"epochs": epochs, "fits": fits, "optimizer": optimizer, "step": step,
            "head-only": head_only, "frozen": list(frozen), "factors": factors,
            "batch-rows": rows, "eps": eps,
            "options": {rktorch_name(k): v for k, v in options.items()},
            "rows": noting.rows, "trainable": trainable(module),
            "final": [state[name].reshape(-1).tolist() for name in FINETUNED_NAMES],
            "state-key": finetuning.state_key}


FINETUNED_NAMES = ("backbone.0.weight", "backbone.0.bias", "backbone.1.weight",
                   "backbone.1.bias", "backbone.1.running_mean", "backbone.1.running_var",
                   "head.weight", "head.bias")

PREDICATES = ("should_align", "use_buffers")


def rktorch_name(keyword):
    return keyword.replace("_", "-") + ("?" if keyword in PREDICATES else "")


CASES = {
    "plain": lambda: averaged(),
    "accumulate-2": lambda: averaged(batches=5, accumulate=2),
    "manual-two": lambda: averaged(manual=True),
    "every-2": lambda: averaged(update_every_n_steps=2),
    "start-3": lambda: averaged(update_starting_at_step=3),
    "skip-step": lambda: averaged(skip_step=[0, 1]),
    "no-buffers": lambda: averaged(use_buffers=False),
}

FINETUNING = {
    "plain": lambda: finetuned(epochs=7),
    "no-align": lambda: finetuned(epochs=7, should_align=False),
    "at-0": lambda: finetuned(unfreeze_backbone_at_epoch=0),
    "at-2-ratio": lambda: finetuned(unfreeze_backbone_at_epoch=2, backbone_initial_ratio_lr=0.5),
    "initial": lambda: finetuned(backbone_initial_lr=0.03),
    "initial-above-the-head": lambda: finetuned(backbone_initial_lr=0.25),
    "factors": lambda: finetuned(epochs=6, factors=[9.0, 9.0, 9.0, 1.5, 0.5, 4.0, 1.25]),
    "step": lambda: finetuned(epochs=7, step=[2, 0.5]),
    "step-no-align": lambda: finetuned(epochs=7, step=[1, 0.5], should_align=False),
    "adam": lambda: finetuned(optimizer="adam", rows=4, eps=0.1),
    "head-only": lambda: finetuned(head_only=True),
    "frozen-by-hand": lambda: finetuned(frozen=("backbone.0.weight", "backbone.1.bias")),
    "never-reached": lambda: finetuned(epochs=2, unfreeze_backbone_at_epoch=5),
    "twice": lambda: finetuned(epochs=3, fits=2),
}


def rktd(v):
    if v is None or v is False:
        return "#f"
    if v is True:
        return "#t"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"%s"' % v
    if isinstance(v, dict):
        strings = any("_" in k for k in v)
        return ("#hash(" if strings else "#hasheq(") + " ".join(
            "(" + ('"%s"' % k if strings else k) + " . " + rktd(x) + ")"
            for k, x in v.items()) + ")"
    return "(" + " ".join(rktd(x) for x in v) + ")"


def main():
    warnings.filterwarnings("ignore")
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    averaging, finetuning = ("\n".join("  (%s\n   . %s)" % (name, rktd(cases[name]()))
                                       for name in sorted(cases))
                             for cases in (CASES, FINETUNING))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("#hasheq((lightning . %s)\n (cases . #hasheq(\n%s))\n (finetuning . #hasheq(\n%s)))\n"
                % (rktd(lightning.__version__), averaging, finetuning))


if __name__ == "__main__":
    main()
