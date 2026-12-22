"""Lightning 2.6.5's logged values, the oracle of lightning-logged-values-parity-test.rkt.

A two-epoch fit over seven samples in batches of three logs, at every batch,
one value of each kind: a Python float, a Python int, float32, float64 and
int64 tensors, and a value whose kind changes from batch to batch. Each kind
is logged on step only, on epoch only under each reduction, on both, and on
epoch under a batch size that grows with the batch. Records every row the
logger receives as (step ((key . value) ...)), and trainer.callback_metrics
after the fit, each value as its .item(). Writes
torch/tests/lightning-logged-values.rktd, or the path given as the first
argument; lightning-logged-values-parity-test.rkt regenerates it and compares.
"""

import math
import os
import sys

import lightning
import lightning.pytorch as pl
import torch
from lightning.pytorch.loggers.logger import Logger
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "lightning-logged-values.rktd")

FLOATS = [0.1, 1 / 3, 2.7, 0.7, 1e-3, 5.3, 0.9]
KINDS = ["float", "int", "f32", "f64", "i64", "mixed"]
REDUCTIONS = ["mean", "sum", "min", "max"]


def value(kind, k):
    x = FLOATS[k % len(FLOATS)]
    if kind == "mixed":
        kind = ["float", "f32", "f64", "i64", "int"][k % 5]
    if kind == "float":
        return x
    if kind == "int":
        return round(x * 10)
    if kind == "f32":
        return torch.tensor(x, dtype=torch.float32)
    if kind == "f64":
        return torch.tensor(x, dtype=torch.float64)
    return torch.tensor(round(x * 10), dtype=torch.int64)


class Logging(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(1, 1)
        self.k = 0

    def training_step(self, batch, batch_idx):
        (x,) = batch
        k = self.k
        self.k += 1
        for kind in KINDS:
            self.log(kind + "_step", value(kind, k), on_step=True, on_epoch=False)
            for reduce in REDUCTIONS:
                self.log(kind + "_" + reduce, value(kind, k), on_step=False, on_epoch=True,
                         reduce_fx=reduce)
            self.log(kind + "_both", value(kind, k), on_step=True, on_epoch=True)
            self.log(kind + "_sized", value(kind, k), on_step=False, on_epoch=True,
                     batch_size=k + 1)
        return self.net(x).pow(2).mean()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.0)


class Collecting(Logger):
    def __init__(self):
        super().__init__()
        self.rows = []

    @property
    def name(self):
        return "collecting"

    @property
    def version(self):
        return 0

    def log_hyperparams(self, params, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.rows.append((step, sorted((k, float(v)) for k, v in metrics.items()
                                       if k != "epoch")))


def rktd(v):
    if isinstance(v, float):
        if math.isnan(v):
            return "+nan.0"
        if math.isinf(v):
            return "+inf.0" if v > 0 else "-inf.0"
        return repr(v)
    if isinstance(v, int):
        return repr(v)
    if isinstance(v, str):
        return '"' + v + '"'
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
        return "(" + rktd(v[0]) + " . " + rktd(v[1]) + ")"
    return "(" + " ".join(rktd(x) for x in v) + ")"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    torch.manual_seed(0)
    logger = Collecting()
    trainer = pl.Trainer(max_epochs=2, logger=logger, log_every_n_steps=1,
                         enable_progress_bar=False, enable_model_summary=False,
                         enable_checkpointing=False, accelerator="cpu", devices=1)
    data = DataLoader(TensorDataset(torch.ones(7, 1)), batch_size=3)
    trainer.fit(Logging(), data)
    callback = sorted((k, v.item()) for k, v in trainer.callback_metrics.items())
    rows = "\n".join("   " + rktd(row) for row in logger.rows)
    text = ("#hasheq((lightning . %s)\n"
            "        (torch . %s)\n"
            "        (rows\n         .\n         (\n%s))\n"
            "        (callback-metrics\n         .\n         %s))\n") % (
        rktd(lightning.__version__), rktd(torch.__version__), rows, rktd(callback))
    with open(out, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
