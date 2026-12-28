"""Tensors as JSON with Racket-readable numbers: JSON has no NaN or infinities.
A bool travels as rktorch lists it, 1.0 or 0.0."""
import math

import torch

REFUSALS = (IndexError, NotImplementedError, OverflowError, RuntimeError,
            ValueError)


def rkt(v):
    if isinstance(v, bool):
        return "1.0" if v else "0.0"
    if isinstance(v, int):
        return str(v)
    if math.isnan(v):
        return "+nan.0"
    if math.isinf(v):
        return "+inf.0" if v > 0 else "-inf.0"
    return repr(v)


def packed(t):
    return {"values": [rkt(v) for v in t.flatten().tolist()],
            "shape": list(t.shape),
            "dtype": str(t.dtype).removeprefix("torch.")}


def outcome(make):
    """Every tensor `make` returns, or that PyTorch refuses the call."""
    try:
        out = make()
    except REFUSALS:
        return "refused"
    return [packed(t) for t in (out if isinstance(out, tuple) else (out,))]


def case(inputs, op, fn, args, **opts):
    """One call for `check-twin-cases`: an argument names an input or is a
    number, and an option is Racket's keyword."""
    keywords = {k.replace("-", "_").rstrip("?"): v for k, v in opts.items()}
    return {"op": op,
            "args": [a if isinstance(a, str) else rkt(a) for a in args],
            "opts": {k: v if isinstance(v, bool) else rkt(v)
                     for k, v in opts.items()},
            "result": outcome(lambda: torch.as_tensor(
                fn(*(inputs[a] if isinstance(a, str) else a for a in args),
                   **keywords)))}
