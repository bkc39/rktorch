"""torch.full, torch.tensor and Tensor.fill_ at each dtype's range edges:
what each stores, or that it refuses.

"rounds" marks a fill from a finite half-precision value past the largest
finite one, which rktorch refuses. torch.tensor is not
asked for a float from an exact integer past every double. Values travel as
Racket-readable strings, because JSON carries neither NaN, the infinities nor
-0.0 through read-json; a bool reads back as rktorch's list does, 0.0 or 1.0.
"""
import json
import math

import torch


def rkt(v):
    if isinstance(v, int):
        return str(v)
    if math.isnan(v):
        return "+nan.0"
    if math.isinf(v):
        return "+inf.0" if v > 0 else "-inf.0"
    return repr(v)


def float_probes(dtype):
    top = float(torch.finfo(dtype).max)
    below = torch.nextafter(torch.tensor(top, dtype=dtype),
                            torch.tensor(0.0, dtype=dtype)).item()
    rounding_edge = top + (top - below) / 2
    near = [top, below, math.nextafter(top, math.inf), rounding_edge,
            math.nextafter(rounding_edge, 0.0),
            math.nextafter(rounding_edge, math.inf)]
    return [s * v for v in near for s in (1, -1)] + [
        math.inf, -math.inf, math.nan, 0.0, -0.0, 1e-50]


def int_probes(lo, hi):
    edges = [lo - 1, lo, lo + 1, hi - 1, hi, hi + 1]
    between = [lo - 1.0, lo - 0.5, hi - 0.5, hi + 0.5, hi + 1.0]
    return edges + between + [0.5, -0.5, 1.5, -1.0, float(lo), -0.0,
                              math.inf, -math.inf, math.nan]


FLOATS = ("float16", "bfloat16", "float32", "float64")

PROBES = {
    **{d: float_probes(getattr(torch, d)) for d in FLOATS},
    "int64": int_probes(-2**63, 2**63 - 1) + [2**53 + 1, -(2**53) - 1],
    **{f"int{b}": int_probes(-2**(b - 1), 2**(b - 1) - 1) for b in (8, 16, 32)},
    "uint8": int_probes(0, 255) + [-2, -255, -256, -255.0],
    "bool": int_probes(0, 1),
}
PROBES["float64"] += [2**1024, -(2**1024)]


def stored(make, dtype):
    try:
        t = make()
    except (RuntimeError, OverflowError, ValueError):
        return "refused"
    return rkt(t.float().item() if dtype == "bool" else t.item())


def rounds(v, dtype):
    return (dtype in FLOATS and math.isfinite(v)
            and abs(v) > torch.finfo(getattr(torch, dtype)).max)


def probe(v, dtype):
    dt = getattr(torch, dtype)
    huge = dtype in FLOATS and isinstance(v, int)
    full = stored(lambda: torch.full((1,), v, dtype=dt), dtype)
    return {
        "value": rkt(v),
        "full": full,
        "fill_": stored(lambda: torch.zeros(1, dtype=dt).fill_(v), dtype),
        "tensor": None if huge else stored(
            lambda: torch.tensor([v], dtype=dt), dtype),
        "rounds": full != "refused" and rounds(v, dtype),
    }


print(json.dumps({
    "max": {d: rkt(float(torch.finfo(getattr(torch, d)).max))
            for d in FLOATS},
    "probes": {d: [probe(v, d) for v in vs] for d, vs in PROBES.items()},
}))
