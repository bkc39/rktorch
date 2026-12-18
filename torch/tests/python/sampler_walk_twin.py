"""Epoch orders of a shuffled DataLoader, as a training loop draws them.

A loop over every batch exhausts the iterator, so RandomSampler draws its
trailing permutation; one cut short after `limit` batches draws it only if
the iterator asked that far ahead. Batch size 2, generator seeded 11.
"""
import json
from itertools import islice

import torch
from torch.utils.data import DataLoader, TensorDataset

BATCH, EPOCHS, SEED = 2, 3, 11


def loader(n, workers, drop_last, gen):
    return DataLoader(TensorDataset(torch.arange(n)), batch_size=BATCH,
                      shuffle=True, drop_last=drop_last, generator=gen,
                      num_workers=workers,
                      **({"multiprocessing_context": "fork"} if workers else {}))


def run(n, workers, drop_last, limit):
    gen = torch.Generator().manual_seed(SEED)
    dl = loader(n, workers, drop_last, gen)
    epochs = [[b[0].tolist() for b in islice(dl, limit)] for _ in range(EPOCHS)]
    return {"epochs": epochs, "then": torch.randperm(n, generator=gen).tolist()}


cases = {}
for n in (16, 15):
    for workers in (0, 2):
        for drop_last in (False, True):
            key = f"n{n}w{workers}{'d' if drop_last else ''}"
            cases[key] = {f"limit{limit}": run(n, workers, drop_last, limit)
                          for limit in (3, 5)}
            cases[key]["all"] = run(n, workers, drop_last, None)

print(json.dumps(cases))
