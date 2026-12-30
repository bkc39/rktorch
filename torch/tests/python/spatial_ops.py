"""Padding, resizing, pooling and the activations over their options: values,
dtype and shape, or "refused"."""
import itertools
import json
import math

import torch
import torch.nn.functional as F

from racket_values import case, packed

LINE = [0.5, -1.0, 2.0, 3.5, 4.0, -2.5, 1.0, 0.0, 6.0, 7.0, -3.0, 2.5]


def counted(*dims, dtype=torch.int64):
    return torch.arange(math.prod(dims), dtype=dtype).reshape(dims)


INPUTS = {
    "vector": counted(3),
    "matrix": counted(2, 3),
    "cube": counted(2, 2, 3),
    "rank4": counted(1, 2, 2, 3),
    "rank5": counted(1, 1, 2, 2, 2),
    "bytes": counted(2, 3, dtype=torch.uint8),
    "flags": torch.tensor([[True, False, True]]),
    "floats": torch.tensor([[0.5, -1.5, 2.0], [3.0, 0.0, -4.0]]),
    "zero-dim": torch.tensor(2.5),
    "line": torch.tensor(LINE).reshape(1, 2, 6),
    "image": torch.tensor(LINE).reshape(1, 1, 3, 4),
    "image64": torch.tensor(LINE, dtype=torch.float64).reshape(1, 1, 4, 3),
    "volume": torch.tensor(LINE).reshape(1, 1, 2, 3, 2),
    "byte-image": counted(1, 1, 3, 4, dtype=torch.uint8),
    "int-image": counted(1, 1, 3, 4),
    "channels": counted(1, 8, 2, 1),
    "nines": counted(9, 1, 1),
    "edges": torch.tensor([-math.inf, -30.0, -1.0, -0.0, 0.5, 30.0, math.inf,
                           math.nan]),
    "half": torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float16),
}
MODES = ("constant", "reflect", "replicate", "circular")
PADDED = ("vector", "matrix", "cube", "rank4", "rank5", "bytes", "flags",
          "zero-dim")
PADDINGS = [[], [1], [1, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1], [2, 1, 1, 0],
            [1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 1, 1], [-1, 0, 1, -1],
            [0, 0, 0, 0, 0, 0, 1, 1]]
PADDINGS += [list(p) for p in itertools.product((-4, -1, 0, 1, 2, 3, 4), repeat=2)]
VALUES = (1, 2.5, -1, 255, 256, 300, 1e39, math.nan, -math.inf, 2**63 - 1)

SCALES = (0.5, 1 / 3, 0.7, 1.5, 2, 2.6)
FLAGS = [{}, {"align-corners?": True}, {"align-corners?": False},
         {"antialias?": True}, {"align-corners?": True, "antialias?": True}]
RESIZES = ("nearest", "nearest-exact", "area", "linear", "bilinear", "bicubic",
           "trilinear")
IMAGES = ("line", "image", "image64", "volume", "matrix")
POOL_OPTIONS = [dict(zip(("stride", "padding", "ceil-mode?", "count-include-pad?"),
                         values))
                for values in itertools.product((None, 1, 3), (0, 1), (False, True),
                                                (False, True))]


def reads_unset_memory(name, padding, mode):
    """A circular pad longer than what its own crop leaves: PyTorch 2.14
    answers uninitialized elements."""
    lengths = reversed(INPUTS[name].shape)
    return mode == "circular" and any(
        min(n, n + min(before, 0) + min(after, 0)) < max(before, after) <= n
        for n, before, after in zip(lengths, padding[::2], padding[1::2]))


def pooled(op, fn, names, kernels):
    return [case(INPUTS, op, fn, (name, kernel), **opts)
            for name in names for kernel in kernels for opts in POOL_OPTIONS]


def vanishes(name, target):
    """A length scaled below one, which `area` alone turns into an empty tensor
    and `interpolate` in Racket refuses in every mode."""
    scale = target.get("scale-factor")
    return isinstance(scale, float) and any(
        n * scale < 1 for n in INPUTS[name].shape[2:])


def resized(names, targets, modes=RESIZES, flags=FLAGS):
    return [case(INPUTS, "interpolate", F.interpolate, (name,), mode=mode,
                 **target, **flag)
            for name in names for mode in modes
            for target in targets for flag in flags
            if not (mode == "area" and vanishes(name, target))]


CASES = (
    [case(INPUTS, "pad", F.pad, (name, padding), mode=mode)
     for name in PADDED for padding in PADDINGS for mode in MODES
     if not reads_unset_memory(name, padding, mode)]
    + [case(INPUTS, "pad", F.pad, (name, [1, 2]), value=value, mode=mode)
       for name in ("matrix", "bytes", "flags", "floats") for value in VALUES
       for mode in ("constant", "reflect")]
    + [case(INPUTS, "pad", F.pad, ("matrix", [1, 1]), value=0, mode=mode)
       for mode in MODES]
    + resized(IMAGES, [{"scale-factor": s} for s in SCALES])
    + resized(("line", "image", "volume"), [{"size": n} for n in range(1, 8)],
              flags=FLAGS[:2])
    + resized(("image",), [{"size": [2, 7]}, {"size": [5]}, {"size": [1, 2, 3]},
                           {"scale-factor": [1.5, 0.7]}, {"scale-factor": [2]},
                           {}, {"size": 2, "scale-factor": 2}], flags=FLAGS[:1])
    + resized(("byte-image", "int-image"), [{"size": [5, 3]}, {"scale-factor": 0.7}],
              modes=("nearest", "nearest-exact", "bilinear", "bicubic"))
    + pooled("avg-pool1d", F.avg_pool1d, ("line", "matrix", "floats", "vector"),
             (1, 2, 3, [2]))
    + pooled("avg-pool2d", F.avg_pool2d, ("image", "int-image", "cube"),
             (1, 2, 3, [2, 1]))
    + [case(INPUTS, "avg-pool2d", F.avg_pool2d, ("image", 2),
            **{"divisor-override": n}) for n in (1, 3)]
    + [case(INPUTS, "max-pool2d", F.max_pool2d, ("image", 2), stride=stride,
            **{"ceil-mode?": ceil}) for stride in (None, 1, 3)
       for ceil in (False, True)]
    + [case(INPUTS, "adaptive-avg-pool2d", F.adaptive_avg_pool2d, (name, size))
       for name in ("image", "image64", "cube", "matrix", "vector", "rank5")
       for size in (0, 1, 2, 5, -1, [2, 3], [None, 2], [3, None], [None, None],
                    [None, -1], [2])]
    + [case(INPUTS, "pixel-shuffle", F.pixel_shuffle, (name, r))
       for name in ("channels", "nines", "rank5", "matrix", "image")
       for r in (0, 1, 2, 3)]
    + [case(INPUTS, "cosine-similarity", F.cosine_similarity, (a, b, dim))
       for a in ("floats", "matrix", "vector", "zero-dim", "image")
       for b in ("floats", "matrix", "vector", "zero-dim", "half")
       for dim in (0, 1, -1, 2, -3)]
    + [case(INPUTS, "cosine-similarity", F.cosine_similarity,
            ("floats", "matrix"), eps=eps) for eps in (0, 1e-8, 10)]
    + [case(INPUTS, "elu", F.elu, (name,), **opts)
       for name in ("edges", "floats", "image64", "half", "matrix", "flags")
       for opts in ({}, {"alpha": 0}, {"alpha": 2.5})]
    + [case(INPUTS, "softplus", F.softplus, (name,), **opts)
       for name in ("edges", "floats", "image64", "half", "matrix", "flags")
       for opts in ({}, {"beta": 2}, {"beta": 0.5, "threshold": 1})]
)

print(json.dumps({"inputs": {n: packed(t) for n, t in INPUTS.items()},
                  "cases": CASES}))
