"""torch.arange and torch.full with and without a dtype, and torch.randint for
each seed, stream and dtype: values, dtype and shape, or "refused". A bool
argument stays a JSON bool."""
import json
import math

import torch

from racket_values import outcome, rkt

TOP = 2**63
INTEGERS = ["int64", "int32", "int16", "int8", "uint8"]
FLOATS = ["float64", "float32", "float16", "bfloat16"]

RANGES = [
    (3,), (0,), (3.0,), (-0.5,), (2, 5), (5, 0, -2), (0, 1, 0.5), (0, 3, 1.0),
    (0.0, 3), (5, 5, -1), (-3, 3, 2), (1, 2.5, 0.5),
    (2**60, 2**60 + 3), (2**53 + 1, 2**53 + 4), (-TOP, -TOP + 7, 3),
    (TOP - 5, TOP - 1, 2), (0, 2**62, 2**60),
    (2**62, 0, -2**61), (3, 4, TOP - 1),
    (-2**53, 2**52 + 1, 2**52), (-2**53, 2**53, 6004799503160661),
    (2**53, -2**53, -6004799503160661), (-1, 2**53, 2**52),
    (0, 2**53, (2**53 - 1) // 6361),
    (0, 1, 0), (0, 5, -1), (5, 0), (-3,), (math.nan,), (math.inf,),
    (0, 1, math.nan), (0, TOP), (0, math.inf, math.inf),
    (-math.inf, 0, math.inf),
]
# A range over floats, or at a dtype but int64, is counted in doubles.
DOUBLED_RANGES = [
    (0, 3, math.inf), (3, 0, -math.inf), (0, 0, math.inf), (0, 0, -math.inf),
    (0, 3, -math.inf), (3, 0, math.inf), (0, 3, 1e30), (0, -3, -1e30),
    (2**53 + 1, 2**53, 2.0), (2**53, 2**53 + 1, 2.0),
    (2**53, 2**53 + 1, -1.0),
]
CLOSE_RANGES = [(2**53 + 1, 2**53), (2**53, 2**53 + 1, -1),
                (-2**53, 2**53, 6004799503160661),
                (354405279933298892, 354405279933298893, -22904606151),
                (2**60 + 2, 2**60, 2), (2**60 + 3, 2**60, 2),
                (2**60, 2**60 + 127, -64), (2**60, 2**60 + 126, -64),
                (2**53 + 1, 2.0**53), (2**60, 2**60 + 129, -1000)]
TYPED_RANGES = [(3,), (3.0,), (1, 8, 3), (5, 0, -2), (0.5, 3), (0, 6, 1.5),
                (0, 3, 0.5)]
WIDE_RANGES = [
    (2**60, 2**60 + 3), (2**60, 2.0**60 + 512, 256), (0, 1e19, 1e18),
    (2**53 + 1, 2**53 + 4), (0.5, 2.0**60, 2**59),
]
# These count in doubles but step in int64, then keep the low bits.
NARROWED_RANGES = WIDE_RANGES + [
    (0, 3, TOP - 1), (2**60 + 1, 2**60 + 300, 50), (0, 2**60, 2**58 + 1),
    (-2**53 - 1, 2**53, 2**52 + 1), (2**60 + 1, 2**60 + 301, 129),
    (0, 1e19, TOP - 1), (TOP - 1, TOP - 4, -1), (1 - TOP, TOP - 1, TOP - 1),
    (TOP - 1, TOP - 5000, -1001), (0.5, 2**60, 2**58 + 1),
]
VALUES = [3, 0, -1, 3.0, 0.5, True, False, TOP - 1, -TOP, 2**53 + 1, TOP,
          2**70, math.nan, -math.inf]
TYPED_VALUES = [True, False, 3, 2.5]


EDGES = {"bool": (0, 1), "uint8": (0, 255), "int8": (-128, 127),
         "int16": (-2**15, 2**15 - 1), "int32": (-2**31, 2**31 - 1),
         "int64": (-TOP, TOP - 2), "float16": (-65504, 65504)}


def case(op, call, args, dtype=None, **tracked):
    options = {"dtype": getattr(torch, dtype)} if dtype else {}
    return {"op": op,
            "args": [a if isinstance(a, bool) else rkt(a) for a in args],
            "dtype": dtype,
            "tracked": bool(tracked),
            "result": outcome(
                lambda: call(*args, **options, **tracked).detach())}


def ranged(args, dtype=None, **tracked):
    return case("arange", torch.arange, args, dtype, **tracked)


def filled(value, dtype=None, **tracked):
    return case("full", lambda v, **o: torch.full((2,), v, **o), (value,),
                dtype, **tracked)


def drawn(seed, stream, low, high, dtype):
    def draw():
        if stream == "global":
            torch.manual_seed(seed)
            return torch.randint(low, high, (5,), dtype=getattr(torch, dtype))
        return torch.randint(low, high, (5,), dtype=getattr(torch, dtype),
                             generator=torch.Generator().manual_seed(seed))
    return {"op": "randint", "args": [rkt(low), rkt(high)], "dtype": dtype,
            "seed": seed, "stream": stream, "result": outcome(draw)}


def drawn_rows():
    for dtype, (least, greatest) in EDGES.items():
        ranges = [(least, greatest + 1), (0, 1), (greatest, greatest + 1),
                  (least - 1, 1), (0, greatest + 2),
                  (1, 1), (1, 0)]
        for low, high in ranges:
            for seed in (0, 3):
                for stream in ("global", "own"):
                    yield drawn(seed, stream, low, high, dtype)


ROUNDED = {"bfloat16": (250, 2040, 2**20), "float16": (2040, 4090),
           "float32": (2**24 - 3, 2**26 - 3), "float64": (2**53 - 3, 2**55 - 3)}


def rounded_rows():
    """Short ranges about where a float dtype stops holding every integer."""
    for dtype, starts in ROUNDED.items():
        for start in starts:
            for offset in range(20):
                for length in (1, 2, 5, 17):
                    low = start + offset
                    yield drawn(0, "own", low, low + length, dtype)
                    yield drawn(0, "own", -low - length, -low, dtype)


print(json.dumps({"inferred":
    [ranged(args) for args in RANGES]
    + [ranged(args, d) for d in INTEGERS + FLOATS for args in TYPED_RANGES]
    + [ranged(args, "int64") for args in WIDE_RANGES]
    + [ranged(args, d) for d in [None] + FLOATS for args in DOUBLED_RANGES]
    + [ranged(args, d) for d in INTEGERS
       for args in DOUBLED_RANGES if abs(args[2]) >= 1e30]
    + [ranged(args, d) for d in FLOATS + INTEGERS for args in CLOSE_RANGES]
    + [ranged(args, d) for d in INTEGERS[1:] for args in NARROWED_RANGES]
    + [ranged((250, 260), "uint8")]
    + [ranged(args, requires_grad=True) for args in [(3,), (3.0,)]]
    + [filled(v) for v in VALUES]
    + [filled(v, d) for d in ["bool"] + INTEGERS + FLOATS
       for v in TYPED_VALUES]
    + [filled(v, requires_grad=True) for v in [3, 3.0, True]],
    "drawn": [*drawn_rows(), *rounded_rows()]}))
