"""Epoch orders of a shuffled DataLoader: a loop over it, and Lightning's fit.

A loop over every batch exhausts the iterator, so RandomSampler draws its
trailing permutation; one that stops after `limit` batches draws it only if
the iterator asked that far ahead. Lightning's fetcher pulls a sized loader
for its batches and no further. Batch size 2, generator seeded 11.
"""
import json
import logging
import tempfile
import warnings
from itertools import islice

import torch
from torch.utils.data import DataLoader, TensorDataset

BATCH, EPOCHS, SEED = 2, 3, 11


def loader(n, workers, drop_last):
    gen = torch.Generator().manual_seed(SEED)
    return gen, DataLoader(TensorDataset(torch.arange(n)), batch_size=BATCH,
                           shuffle=True, drop_last=drop_last, generator=gen,
                           num_workers=workers,
                           **({"multiprocessing_context": "fork"} if workers else {}))


def looped(n, workers, drop_last, limit):
    gen, dl = loader(n, workers, drop_last)
    epochs = [[b[0].tolist() for b in islice(dl, limit)] for _ in range(EPOCHS)]
    return {"epochs": epochs, "then": torch.randperm(n, generator=gen).tolist()}


def fitted(n, workers, drop_last, limit):
    import lightning.pytorch as pl

    class Recording(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Linear(1, 1)
            self.seen = []

        def training_step(self, batch, _i):
            self.seen.append(batch[0].tolist())
            return self.net(batch[0].float().unsqueeze(1)).sum()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.0)

    gen, dl = loader(n, workers, drop_last)
    model = Recording()
    pl.Trainer(max_epochs=EPOCHS, limit_train_batches=limit or 1.0, logger=False,
               enable_checkpointing=False, enable_progress_bar=False,
               enable_model_summary=False, num_sanity_val_steps=0,
               default_root_dir=tempfile.mkdtemp()).fit(model, dl)
    per_epoch = min(limit or len(dl), len(dl))
    epochs = [model.seen[k:k + per_epoch] for k in range(0, len(model.seen), per_epoch)]
    return {"epochs": epochs, "then": torch.randperm(n, generator=gen).tolist()}


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    try:
        import lightning  # noqa: F401
        runs = {"loop": looped, "fit": fitted}
    except ImportError:
        runs = {"loop": looped}
    out = {}
    for name, run in runs.items():
        out[name] = {}
        for n in (16, 15):
            for workers in (0, 2):
                for drop_last in (False, True):
                    key = f"n{n}w{workers}{'d' if drop_last else ''}"
                    out[name][key] = {f"limit{limit}": run(n, workers, drop_last, limit)
                                      for limit in (3, 5)}
                    out[name][key]["all"] = run(n, workers, drop_last, None)
    print(json.dumps(out))
