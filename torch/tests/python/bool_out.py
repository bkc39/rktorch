"""Tensor.tolist() and Tensor.item() of bool tensors: made by each comparison
and predicate, at ranks 0 to 3, and through views. A bool is a JSON bool."""
import json
import math

import torch

from racket_values import REFUSALS, packed

INPUTS = {
    "rank-0": torch.tensor(2.5),
    "rank-0-zero": torch.tensor(0.0),
    "rank-1": torch.tensor([0.0, 1.0, math.nan, -math.inf]),
    "rank-2": torch.tensor([[1.0, math.nan], [-2.0, 3.0], [math.inf, 0.0]]),
    "rank-3": torch.arange(-4.0, 4.0).reshape(2, 2, 2),
    "one": torch.tensor([[[1.0]]]),
    "empty": torch.zeros(0, 3),
}
OPS = {
    "eq": lambda t: t == 1,
    "ne": lambda t: t != 1,
    "lt": lambda t: t < 1,
    "le": lambda t: t <= 1,
    "gt": lambda t: t > 1,
    "ge": lambda t: t >= 1,
    "isnan": torch.isnan,
    "isfinite": torch.isfinite,
    "logical-not": torch.logical_not,
    "any": torch.any,
    "all": torch.all,
    "flipped": lambda t: (t > 0).transpose(-2, -1),
    "last": lambda t: (t > 0).select(-1, -1),
}


def read(t):
    try:
        one = t.item()
    except REFUSALS:
        one = "refused"
    return {"tolist": t.flatten().tolist(), "item": one}


def row(name, op):
    try:
        made = OPS[op](INPUTS[name])
    except REFUSALS:
        return None
    return {"input": name, "op": op, **read(made)}


print(json.dumps({
    "inputs": {name: packed(t) for name, t in INPUTS.items()},
    "rows": [r for name in INPUTS for op in OPS if (r := row(name, op))],
}))
