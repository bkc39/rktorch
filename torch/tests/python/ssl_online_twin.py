"""Lightning twin of ssl-online-evaluator, the oracle of
ssl-online-evaluator-parity-test.rkt (#645).

pl_bolts is not in the parity environment, so its SSLOnlineEvaluator is
re-implemented here from the pl_bolts source with drop_p=0 and no hidden
layer. As in the spec, it reads the features the training step returned in
outputs["features"] rather than running a second forward, and the fit does not
accumulate. Validation scores the head on the features the validation step
returns, as #:val-features does, logging the epoch means pl_bolts logs, each
batch weighted by its size. Writes the data, the trainer's initial weights, the
head's initial weights (torch.manual_seed(HEAD_SEED); nn.Linear(Z, C)), every
row Lightning hands its logger and the head's parameters after every step to
torch/tests/ssl-online-twin.rktd, or the path given as the first argument;
ssl-online-evaluator-parity-test.rkt checks the committed fixture and, where
Lightning is installed, regenerates it and compares.
"""

import copy
import logging
import os
import sys
import warnings

import lightning
import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from lightning.pytorch.loggers.logger import Logger
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                   "ssl-online-twin.rktd")

N, NV, D, Z, C = 48, 20, 6, 8, 4
BATCH, EPOCHS, LR, HEAD_SEED = 8, 2, 0.01, 3

logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


class Symbol(str):
    pass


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
    if isinstance(v, dict):
        return "#hasheq(" + " ".join(
            "(" + k + " . " + rktd(x) + ")" for k, x in v.items()) + ")"
    return "(" + " ".join(rktd(x) for x in v) + ")"


class Encoder(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(D, Z)
        self.head = nn.Linear(Z, C)

    def training_step(self, batch, _):
        x, y = batch
        z = self.encoder(x)
        return {"loss": F.cross_entropy(self.head(z), y), "features": z}

    def validation_step(self, batch, _):
        x, _ = batch
        return self.encoder(x)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


class SSLOnlineEvaluator(pl.Callback):
    def __init__(self, head):
        self.online_evaluator = copy.deepcopy(head)
        self.heads = []

    def on_fit_start(self, trainer, pl_module):
        self.online_evaluator.to(pl_module.device)
        self.optimizer = torch.optim.Adam(self.online_evaluator.parameters(), lr=LR)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        _, y = batch
        representations = outputs["features"].detach().float()
        mlp_logits = self.online_evaluator(representations)
        mlp_loss = F.cross_entropy(mlp_logits, y)
        train_acc = (mlp_logits.softmax(-1).argmax(-1) == y).float().mean()
        mlp_loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        pl_module.log("online_train_acc", train_acc, on_step=True, on_epoch=False)
        pl_module.log("online_train_loss", mlp_loss, on_step=True, on_epoch=False)
        self.heads.append(linear_lists(self.online_evaluator))

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                                dataloader_idx=0):
        _, y = batch
        with torch.no_grad():
            mlp_logits = self.online_evaluator(outputs.detach().float())
            mlp_loss = F.cross_entropy(mlp_logits, y)
            val_acc = (mlp_logits.softmax(-1).argmax(-1) == y).float().mean()
        n = y.shape[0]
        pl_module.log("online_val_acc", val_acc, on_step=False, on_epoch=True, batch_size=n)
        pl_module.log("online_val_loss", mlp_loss, on_step=False, on_epoch=True, batch_size=n)


class Rows(Logger):
    def __init__(self):
        super().__init__()
        self.rows = []

    name = version = "rows"

    def log_hyperparams(self, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.rows.append({Symbol("step"): step,
                          Symbol("metrics"): {Symbol(k): float(v) for k, v in
                                              sorted(metrics.items())}})


def linear_lists(layer):
    return {Symbol("weight"): layer.weight.tolist(), Symbol("bias"): layer.bias.tolist()}


def main():
    torch.manual_seed(0)
    x = torch.randn(N, D)
    y = torch.arange(N) % C
    val_x = torch.randn(NV, D)
    val_y = torch.arange(NV) % C
    model = Encoder()
    trainer_init = {Symbol("encoder"): linear_lists(model.encoder),
                    Symbol("head"): linear_lists(model.head)}
    torch.manual_seed(HEAD_SEED)
    head = nn.Linear(Z, C)
    evaluator = SSLOnlineEvaluator(head)
    rows = Rows()
    trainer = pl.Trainer(max_epochs=EPOCHS, accelerator="cpu", logger=rows,
                         callbacks=[evaluator], log_every_n_steps=1,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False)
    trainer.fit(model, DataLoader(TensorDataset(x, y), batch_size=BATCH),
                DataLoader(TensorDataset(val_x, val_y), batch_size=BATCH))
    fixture = {
        Symbol("lightning"): lightning.__version__,
        Symbol("torch"): torch.__version__.split("+")[0],
        Symbol("z-dim"): Z, Symbol("classes"): C, Symbol("batch-size"): BATCH,
        Symbol("epochs"): EPOCHS, Symbol("lr"): LR, Symbol("head-seed"): HEAD_SEED,
        Symbol("x"): x.tolist(), Symbol("y"): y.tolist(),
        Symbol("val-x"): val_x.tolist(), Symbol("val-y"): val_y.tolist(),
        Symbol("trainer-init"): trainer_init,
        Symbol("head-init"): linear_lists(head),
        Symbol("rows"): rows.rows,
        Symbol("heads"): evaluator.heads,
    }
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    with open(out, "w") as f:
        f.write(rktd(fixture) + "\n")


if __name__ == "__main__":
    main()
