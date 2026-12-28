"""int8, int16 and int32 tensors: what torch.tensor makes of a number at each
dtype's edges, the printed forms, and a safetensors file rktorch wrote.

RKTORCH_SMALL_INTEGERS names that file. It is read with the safetensors
package where there is one, and from its own header where there is not.
"""
import json
import math
import os
import struct

import torch

DTYPES = {"int8": torch.int8, "int16": torch.int16, "int32": torch.int32}
TAGS = {"I8": torch.int8, "I16": torch.int16, "I32": torch.int32}


def racket(v):
    if isinstance(v, int):
        return str(v)
    if math.isfinite(v):
        return repr(v)
    return "+nan.0" if math.isnan(v) else "+inf.0" if v > 0 else "-inf.0"


def edges(dtype):
    info = torch.iinfo(dtype)
    whole = [e + d for e in (info.min, info.max) for d in (-1, 0, 1)]
    return (whole + [float(v) for v in whole]
            + [e + d for e in (info.min, 0, info.max) for d in (-0.5, 0.5)]
            + [math.inf, -math.inf, math.nan])


def made(v, dtype):
    try:
        return torch.tensor([v], dtype=dtype).item()
    except (RuntimeError, OverflowError, ValueError):
        return None


def printed(dtype):
    counted = torch.arange(1200).to(dtype)
    return [repr(t) for t in (
        torch.tensor([], dtype=dtype), torch.zeros(0, 3, dtype=dtype),
        torch.tensor(-5, dtype=dtype),
        torch.tensor([[1, -20], [3, 4]], dtype=dtype),
        torch.tensor([torch.iinfo(dtype).min, 0, torch.iinfo(dtype).max],
                     dtype=dtype),
        counted, counted.reshape(2, 600))]


def by_header(path):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    body = data[8 + n:]
    return {name: torch.frombuffer(bytearray(body[slice(*e["data_offsets"])]),
                                   dtype=TAGS[e["dtype"]]).reshape(e["shape"])
            for name, e in header.items() if name != "__metadata__"}


def saved(path):
    try:
        from safetensors.torch import load_file
    except ImportError:
        load_file = by_header
    return {name: {"dtype": str(t.dtype), "values": t.tolist()}
            for name, t in load_file(path).items()}


print(json.dumps({
    "made": {name: [[racket(v), made(v, dtype)] for v in edges(dtype)]
             for name, dtype in DTYPES.items()},
    "printed": {name: printed(dtype) for name, dtype in DTYPES.items()},
    "saved": saved(os.environ["RKTORCH_SMALL_INTEGERS"]),
}))
