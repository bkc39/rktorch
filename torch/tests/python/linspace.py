"""torch.linspace over random endpoints and step counts at every dtype but
bool. A row is [dtype, start, end, steps, values], and values is None where
PyTorch refuses an endpoint the dtype cannot hold. An endpoint is the text of
the number, an integer or a float, as Python was given it."""
import json
import random

import torch

FLOATS = ["float32", "float64", "float16", "bfloat16"]
INTEGERS = ["int64", "int32", "int16", "int8", "uint8"]
rng = random.Random(0)


def endpoint(dtype):
    t = getattr(torch, dtype)
    if dtype in FLOATS:
        return rng.choice([rng.randint(-50, 50), rng.uniform(-50, 50)])
    info = torch.iinfo(t)
    low, high = max(info.min, -10**6), min(info.max, 10**6)
    return rng.choice([rng.randint(low, high), rng.uniform(low, high)])


def spaced(dtype, start, end, steps):
    try:
        return torch.linspace(start, end, steps,
                              dtype=getattr(torch, dtype)).tolist()
    except RuntimeError:
        return None


def row(dtype, start, end, steps):
    return [dtype, repr(start), repr(end), steps,
            spaced(dtype, start, end, steps)]


rows = [row(dtype, endpoint(dtype), endpoint(dtype), steps)
        for dtype in FLOATS + INTEGERS
        for steps in [0, 1, 2, 3] + [rng.randint(4, 70) for _ in range(12)]]
rows += [row("int64", 2**53 + 1, 2**53 + 1, 1), row("int64", 0, 10, 5),
         row("int64", 0, 2**53 + 1, 2), row("int64", 2**53 + 1, 0, 2),
         row("int64", -2**63, 0, 2), row("int64", 0, 2**63 - 1, 1),
         row("int8", 0, 300, 5), row("int8", 300, 0, 1),
         row("uint8", -1, 10, 3), row("int16", 0, 40000.0, 2)]
print(json.dumps({
    "rows": rows,
    "default": str(torch.linspace(0, 10, 5).dtype).removeprefix("torch."),
}))
