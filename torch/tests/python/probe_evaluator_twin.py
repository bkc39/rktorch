"""Lightning twin of probe-evaluator, for probe-evaluator-parity-test.rkt.

Reads the images, labels and initial weights the test wrote to the file
named by RKTORCH_PROBE_PAYLOAD, fits the same small classifier in file order
with Lightning, and probes its encoder from a Callback: the 19_dino.py split,
features and probe_suite at the start of training (the untrained encoder and
the raw pixels), at every second epoch's end and at the last. Prints the rows
Lightning hands its logger, each with its step, and the smallest similarity
gap, over every probe, between a query's 20th and 21st neighbours when their
labels differ.
"""
import contextlib
import importlib.util
import json
import logging
import os
import warnings

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.loggers.logger import Logger
from torch import nn

from pretrained_common import load_safetensors

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS = 3
EVERY = 2
BATCH = 50

logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

spec = importlib.util.spec_from_file_location(
    "dino", os.path.join(HERE, "..", "..", "..", "examples", "python", "19_dino.py"))
dino = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dino)
dino.SELECT_PER_CLASS = 5

payload = load_safetensors(os.environ["RKTORCH_PROBE_PAYLOAD"])
IMAGES = payload.pop("images").to(torch.uint8)
LABELS = payload.pop("labels")
MEAN = torch.tensor(dino.MEAN)[:, None, None]
STD = torch.tensor(dino.STD)[:, None, None]
FIT, SELECT = dino.stratified_split(LABELS)

gaps = []


def smallest_gap(fit_x, fit_y, x, leave_one_out):
    sim = F.normalize(x, dim=1) @ F.normalize(fit_x, dim=1).T
    if leave_one_out:
        sim.fill_diagonal_(-float("inf"))
    top, idx = sim.topk(dino.KNN_K + 1, dim=1)
    differ = fit_y[idx[:, -2]] != fit_y[idx[:, -1]]
    return (top[:, -2] - top[:, -1])[differ].min().item()


def scores(encoder, mean, std):
    x = dino.features(encoder, IMAGES, mean, std, contextlib.nullcontext)
    fit, select, fit_y, select_y = x[FIT], x[SELECT], LABELS[FIT], LABELS[SELECT]
    fit_std, select_std = dino.standardise(fit, select)
    gaps.append(smallest_gap(fit_std, fit_y, fit_std, True))
    gaps.append(smallest_gap(fit_std, fit_y, select_std, False))
    suite = dino.probe_suite(fit, select, select, fit_y, select_y, select_y)
    return {"train-acc": suite["linear"]["train"], "val-acc": suite["linear"]["val"],
            "knn-train-acc": suite["knn"]["train"], "knn-val-acc": suite["knn"]["val"],
            "weight-decay": suite["linear"]["weight_decay"]}


class Classifier(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(48, 16), nn.GELU())
        self.head = nn.Linear(16, 10)

    def training_step(self, batch, _):
        x, y = batch
        x = (x.float() / 255.0 - MEAN) / STD
        return F.cross_entropy(self.head(self.encoder(x)), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.5)


class Evaluator(pl.Callback):
    def on_train_start(self, trainer, module):
        self.floors = {"random-init": scores(module.encoder, MEAN, STD),
                       "pixels": scores(nn.Flatten(), 0.0, 1.0)}
        for floor, found in self.floors.items():
            del found["weight-decay"]
            for key, v in found.items():
                module.log(f"probe/{floor}/{key}", v, batch_size=1)

    def on_train_epoch_end(self, trainer, module):
        done = trainer.current_epoch + 1
        if done % EVERY and done != trainer.max_epochs:
            return
        found = scores(module.encoder, MEAN, STD)
        for key, v in found.items():
            module.log(f"probe/{key}", v, batch_size=1)
        for floor, held in self.floors.items():
            for key in ("val-acc", "knn-val-acc"):
                module.log(f"probe/{key}-over-{floor}", found[key] - held[key], batch_size=1)


class Rows(Logger):
    def __init__(self):
        super().__init__()
        self.rows = []

    name = version = "rows"

    def log_hyperparams(self, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.rows.append({"step": step, "metrics": dict(metrics)})


model = Classifier()
model.load_state_dict(payload)
rows = Rows()
trainer = pl.Trainer(max_epochs=EPOCHS, accelerator="cpu", logger=rows,
                     callbacks=[Evaluator()], enable_checkpointing=False,
                     enable_progress_bar=False, enable_model_summary=False)
trainer.fit(model, torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(IMAGES, LABELS), batch_size=BATCH))
print(json.dumps({"rows": rows.rows, "smallest_gap": min(gaps),
                  "select": SELECT.tolist()}))
