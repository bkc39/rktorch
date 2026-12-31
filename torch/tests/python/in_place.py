"""Ops in place: what the receiver holds afterwards, or "refused"."""
import json
import math

import torch

from racket_values import case, packed

INPUTS = {
    "float32": torch.tensor([[1.0, -2.5, 3.0], [0.0, 5.0, -6.0]]),
    "float64": torch.tensor([[0.1, 1e300, -3.0], [2.0, 0.5, 7.0]],
                            dtype=torch.float64),
    "float16": torch.tensor([[1.0, 2.0, 60000.0], [0.5, -1.0, 3.0]],
                            dtype=torch.float16),
    "int64": torch.tensor([[7, -2, 7], [0, 5, -9]]),
    "int8": torch.tensor([[100, -100, 1], [2, 3, 4]], dtype=torch.int8),
    "uint8": torch.tensor([[250, 0, 3], [200, 100, 1]], dtype=torch.uint8),
    "bool": torch.tensor([[True, False, False], [False, True, True]]),
    "float16-edge": torch.tensor([3.0, 0.0, 1.0], dtype=torch.float16),
    "bfloat16-edge": torch.tensor([3.0, 0.0, 1.0], dtype=torch.bfloat16),
    "row": torch.tensor([1, 2, 3]),
    "matrix": torch.zeros(3, 3),
    "whole": torch.tensor(6),
    "fraction": torch.tensor(2.5),
    "nan": torch.tensor(math.nan),
    "one-element": torch.tensor([2.0]),
}
RECEIVERS = ("float32", "float64", "float16", "int64", "int8", "uint8", "bool")
OPERANDS = RECEIVERS + ("row", "matrix", "whole", "fraction", 3, 10, 2.5, 2.0)


def on_copy(fn):
    return lambda t, *args, **opts: fn(t.clone(), *args, **opts)


def scaled(op, fn, args, alpha):
    return case(INPUTS, op, on_copy(fn), args, alpha=alpha)


CASES = (
    [case(INPUTS, op, on_copy(fn), (t, other))
     for op, fn in (("add!", torch.Tensor.add_), ("mul!", torch.Tensor.mul_))
     for t in RECEIVERS for other in OPERANDS]
    + [case(INPUTS, op, on_copy(fn), (t, other))
       for op, fn in (("add!", torch.Tensor.add_), ("mul!", torch.Tensor.mul_))
       for t in ("float16-edge", "bfloat16-edge")
       for other in (0.1, 1 / 3, 70000)]
    + [scaled("add!", torch.Tensor.add_, (t, other), alpha)
       for t in RECEIVERS for other in ("float32", "row", "bool", 3)
       for alpha in (2, -1, 0.5, 2.0)]
    + [scaled("sub!", torch.Tensor.sub_, (t, other), alpha)
       for t in RECEIVERS for other in ("row", "float32", "bool", "fraction")
       for alpha in (1, 2, 0.5)]
    + [case(INPUTS, "sin!", on_copy(torch.Tensor.sin_), (t,)) for t in RECEIVERS]
    + [case(INPUTS, "fill!", on_copy(torch.Tensor.fill_), (t, value))
       for t in RECEIVERS
       for value in (1, -1, 2.5, math.nan, "whole", "fraction", "nan", "one-element")]
)

print(json.dumps({"inputs": {n: packed(t) for n, t in INPUTS.items()},
                  "cases": CASES}))
