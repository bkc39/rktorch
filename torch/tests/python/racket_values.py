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
    """One call for `check-twin-cases`: an argument or option is a number, a
    boolean, None, the name of an input, other text, or a list of these, and an
    option is Racket's keyword."""
    def is_input(v):
        return isinstance(v, str) and v in inputs

    def sent(v):
        if isinstance(v, (list, tuple)):
            return [sent(x) for x in v]
        if v is None or isinstance(v, bool) or is_input(v):
            return v
        return {"text": v} if isinstance(v, str) else rkt(v)

    def given(v):
        if isinstance(v, (list, tuple)):
            return [given(x) for x in v]
        return inputs[v] if is_input(v) else v

    keywords = {k.replace("-", "_").rstrip("?"): given(v)
                for k, v in opts.items()}
    return {"op": op,
            "args": [sent(a) for a in args],
            "opts": {k: sent(v) for k, v in opts.items()},
            "result": outcome(lambda: torch.as_tensor(
                fn(*map(given, args), **keywords)))}
