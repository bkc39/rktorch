"""torch.empty and torch.empty_like: dtype, shape and requires_grad, and the
values deterministic algorithms fill them with, as text. Without that switch
the values are unset, so none are recorded."""
import json

import torch

DTYPES = ["float32", "float64", "int64", "uint8", "bool", "float16",
          "bfloat16", "int8", "int16", "int32"]
SHAPES = [[], [0], [3], [2, 0], [2, 3]]


def placed(t):
    return [str(t.dtype).removeprefix("torch."), list(t.shape),
            t.requires_grad]


def filled(t):
    return [repr(float(v)) if t.is_floating_point() else str(int(v))
            for v in t.flatten().tolist()]


def row(name, shape):
    dtype = getattr(torch, name)
    source = torch.zeros(shape, dtype=dtype)
    made = [torch.empty(shape, dtype=dtype), torch.empty_like(source),
            torch.empty_like(torch.zeros(shape), dtype=dtype)]
    return [name, shape, [[placed(t), filled(t)] for t in made]]


torch.use_deterministic_algorithms(True)
tracked = torch.ones(2, requires_grad=True)
print(json.dumps({
    "rows": [row(d, s) for d in DTYPES for s in SHAPES],
    "defaults": [placed(t) for t in [
        torch.empty(2, 3), torch.empty(2, requires_grad=True),
        torch.empty_like(tracked),
        torch.empty_like(tracked, requires_grad=True)]],
}))
