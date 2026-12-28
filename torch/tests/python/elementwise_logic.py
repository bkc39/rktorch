"""Elementwise and logical ops at their edges: values, dtype and shape, or
"refused". An argument is the name of an input or a number."""
import itertools
import json
import math

import torch

from racket_values import outcome, packed, rkt

NAN = math.nan
INF = math.inf
EDGES = [-INF, -7.0, -2.5, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 7.0, INF, NAN]

INPUTS = {
    "edges": torch.tensor(EDGES),
    "edges64": torch.tensor(EDGES, dtype=torch.float64),
    "dividends": torch.tensor([-7.0, -2.5, -0.0, 0.0, 2.5, 7.0, INF, NAN])[:, None],
    "divisors": torch.tensor([-INF, -3.0, -0.0, 0.0, 3.0, INF, NAN]),
    "int64": torch.tensor([-7, 7, 0, 5]),
    "signs": torch.tensor([[3], [-3]]),
    "zero": torch.tensor([0]),
    "bytes": torch.tensor([[200], [3], [255]], dtype=torch.uint8),
    "uint8": torch.tensor([200, 3, 0, 255], dtype=torch.uint8),
    "bool": torch.tensor([True, False, True, False]),
    "flags": torch.tensor([True, True, False, False]),
    "near": torch.tensor([1.0, 1.0 + 2**-13, 2.0, INF]),
    "far": torch.tensor([1.0, 1.0, 2.5, INF]),
    "empty": torch.zeros(0),
}

UNARY = {"floor": torch.floor, "ceil": torch.ceil, "round": torch.round,
         "asin": torch.asin, "sign": torch.sign, "log1p": torch.log1p,
         "isnan": torch.isnan, "isinf": torch.isinf,
         "isfinite": torch.isfinite, "logical-not": torch.logical_not}


def case(op, fn, args, **opts):
    def value(a):
        return INPUTS[a] if isinstance(a, str) else a

    keywords = {k.replace("-", "_").rstrip("?"): v for k, v in opts.items()}
    return {"op": op,
            "args": [a if isinstance(a, str) else rkt(a) for a in args],
            "opts": {k: v if isinstance(v, bool) else rkt(v)
                     for k, v in opts.items()},
            "result": outcome(lambda: torch.as_tensor(
                fn(*map(value, args), **keywords)))}


REMAINDERS = ([("dividends", "divisors")]
              + list(itertools.product(
                  ("int64", "uint8", "bool", "edges"),
                  ("signs", "zero", "bytes", "flags", 3, -3, 0, 2.5, INF)))
              + [(n, d) for n in (7, -7, 2.5)
                 for d in ("signs", "divisors", "bytes", "bool", "zero")])
XORS = list(itertools.product(
    ("int64", "uint8", "bool", "edges"),
    ("int64", "uint8", "flags", 3, 300, -1))) + [
        (300, "uint8"), (1, "bool"), (-1, "int64")]
PAIRS = list(itertools.product(("int64", "uint8", "bool"), ("flags", "signs")))
PAIRS += [("edges", "edges64"), ("empty", "empty"), ("near", "far"),
          ("int64", "uint8"), ("empty", "near")]
SAME = [("near", "far"), ("far", "near"), ("edges", "edges"), ("int64", "signs"),
        ("empty", "empty"), ("bool", "flags"), ("int64", "near")]
TOLERANCES = [{}, {"rtol": 2.0**-13}, {"rtol": 2.0**-14}, {"rtol": 0.0, "atol": 2.0**-13},
              {"rtol": 0.0, "atol": 0.5}, {"rtol": 0.0, "atol": 0.0}]

CASES = (
    [case(op, fn, (name,)) for op, fn in UNARY.items() for name in INPUTS]
    + [case("round", torch.round, (name,), decimals=d)
       for name in ("edges", "edges64", "divisors", "int64") for d in (-1, 0, 1, 3)]
    + [case("remainder", torch.remainder, args) for args in REMAINDERS]
    + [case("bitwise-xor", torch.bitwise_xor, args) for args in XORS]
    + [case(op, fn, args) for args in PAIRS
       for op, fn in (("logical-and", torch.logical_and),
                      ("logical-or", torch.logical_or))]
    + [case("equal", torch.equal, args)
       for args in PAIRS + SAME + [("int64", "int64"), ("signs", "zero")]]
    + [case(op, fn, args, **{"equal-nan?": n}, **t)
       for op, fn in (("isclose", torch.isclose), ("allclose", torch.allclose))
       for args in SAME for t in TOLERANCES for n in (False, True)]
)

print(json.dumps({"inputs": {n: packed(t) for n, t in INPUTS.items()},
                  "cases": CASES}))
