"""Lightning 2.6.5's EMAWeightAveraging, the oracle of
ema-weight-averaging-test.rkt and weights-parity-test.rkt (#648).

Each case fits a batch norm and a linear layer from fixed weights on fixed
data. After every training batch it records the global step, the number of
updates, the training weights and, once there is one, the average. It also
records the callback's state, the averaging_state keys of a checkpoint saved
at the end of the last epoch and the weights the fit ends with. The options
carry rktorch's keyword names, so the fixture is the input of both sides.
num_batches_tracked is left out: Lightning averages and truncates it. Writes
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
from lightning.pytorch.callbacks import Callback, EMAWeightAveraging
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


def loader(batches):
    xs = torch.arange(4 * batches, dtype=torch.float32).reshape(2 * batches, 2)
    xs = torch.sin(xs * xs + 1.0)
    return DataLoader(TensorDataset(xs, xs[:, :1] - 2 * xs[:, 1:]), batch_size=2)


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


def rktorch_name(keyword):
    return keyword.replace("_", "-") + ("?" if keyword == "use_buffers" else "")


CASES = {
    "plain": lambda: averaged(),
    "accumulate-2": lambda: averaged(batches=5, accumulate=2),
    "manual-two": lambda: averaged(manual=True),
    "every-2": lambda: averaged(update_every_n_steps=2),
    "start-3": lambda: averaged(update_starting_at_step=3),
    "skip-step": lambda: averaged(skip_step=[0, 1]),
    "no-buffers": lambda: averaged(use_buffers=False),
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
    cases = "\n".join("  (%s\n   . %s)" % (name, rktd(CASES[name]())) for name in sorted(CASES))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("#hasheq((lightning . %s)\n (cases . #hasheq(\n%s)))\n"
                % (rktd(lightning.__version__), cases))


if __name__ == "__main__":
    main()
