"""The shape ops, one-hot and unique: every tensor a call returns and whether
each is in its first input's storage, or "refused". A string argument names an
input."""
import json

import torch

from racket_values import outcome, packed

INPUTS = {
    f"{dtype}-{'x'.join(map(str, shape)) or 'point'}":
        torch.arange(torch.Size(shape).numel()).reshape(shape).to(
            getattr(torch, dtype))
    for dtype in ("int64", "float32")
    for shape in ((), (0,), (5,), (2, 3), (2, 3, 4), (0, 3))
} | {
    "bool": torch.tensor([[True, False, True], [False, False, True]]),
    "repeated": torch.tensor([[3, 1, 3], [-2, 1, 3]]),
    "signed-zeros": torch.tensor([float("nan"), 0.0, -0.0, 1.5, float("nan"),
                                  float("inf"), 1.5]),
    "classes": torch.tensor([[2, 0], [1, 3]]),
    "int32": torch.tensor([1, 0], dtype=torch.int32),
    "one-count": torch.tensor([2]),
    "two-counts": torch.tensor([1, 3]),
    "three-counts": torch.tensor([0, 2, 1]),
    "five-counts": torch.tensor([1, 0, 2, 0, 1], dtype=torch.uint8),
    "no-counts": torch.tensor([], dtype=torch.int64),
    "float-counts": torch.tensor([1.0, 2.0]),
    "bool-counts": torch.tensor([True, False]),
}
TENSORS = [name for name in INPUTS if "int64-" in name or "float32-" in name]
DIMS = (0, -1, 3)


def value(a):
    if isinstance(a, list):
        return [value(x) for x in a]
    return INPUTS[a] if isinstance(a, str) else a


def row(op, fn, *args, **opts):
    returned = outcome(lambda: tensors(fn, args, opts))
    return {"op": op, "args": args, "opts": opts,
            "result": returned,
            "shared": [] if returned == "refused" else
            [shares(t, args) for t in tensors(fn, args, opts)]}


def tensors(fn, args, opts):
    made = fn(*map(value, args), **opts)
    return (made,) if isinstance(made, torch.Tensor) else tuple(made)


def shares(t, args):
    first = value(args[0][0] if isinstance(args[0], list) else args[0])
    return (t.numel() > 0 and t.untyped_storage().data_ptr()
            == first.untyped_storage().data_ptr())


def grids(ts, indexing):
    return torch.meshgrid(*ts, indexing=indexing)


def distinct(t, return_inverse=False, return_counts=False):
    return torch.unique(t, return_inverse=return_inverse,
                        return_counts=return_counts)


one_hot = torch.nn.functional.one_hot
SIZES = {"5": [[2, 3], [5], [0, 5], [1, 3]], "2x3": [[1, 1], [2]],
         "2x3x4": [[1, 1], [1, 3]], "0": [[0], [0, 0]], "0x3": [[0], [1, 2]]}

ROWS = (
    [row("diag", torch.diag, t, k)
     for t in TENSORS + ["bool"] for k in (-2, -1, 0, 1, 2, 9)]
    + [row("split", torch.split, t, n, d)
       for t in TENSORS for n in (0, 1, 2, 9) for d in DIMS]
    + [row(op, fn, t, sizes, d)
       for op, fn in (("split", torch.split),
                      ("split-with-sizes", torch.split_with_sizes))
       for t in TENSORS for sizes in SIZES.get(t.partition("-")[2], [[1]])
       for d in DIMS]
    + [row("chunk", torch.chunk, t, n, d)
       for t in TENSORS for n in (1, 4, 10) for d in DIMS]
    + [row("unbind", torch.unbind, t, d) for t in TENSORS for d in DIMS]
    + [row("repeat-interleave", torch.repeat_interleave, t, n, d)
       for t in TENSORS
       for n in (0, 1, 3, "one-count", "two-counts", "three-counts",
                 "five-counts", "no-counts", "float-counts", "bool-counts")
       for d in (None, *DIMS)]
    + [row("repeat", torch.Tensor.repeat, t, counts)
       for t in TENSORS
       for counts in ([2], [1], [2, 1], [1, 1], [0, 2], [2, 1, 3],
                      [2, 1, 1, 2])]
    + [row("expand", torch.Tensor.expand, t, sizes)
       for t in TENSORS
       for sizes in ([5], [-1], [4, 5], [-1, 5], [2, 3], [2, -1], [4, -1, -1],
                     [0, 3], [0], [4, 1], [2, 3, 4], [2, 2, 3, 4], [7])]
    + [row("expand", torch.Tensor.expand, "one-count", sizes)
       for sizes in ([4], [0], [3, 4], [-1], [2, -1])]
    + [row("meshgrid", grids, ts, indexing=ij)
       for ts in (["int64-5"], ["int64-5", "one-count"],
                  ["two-counts", "int64-5", "three-counts"],
                  ["int64-point", "two-counts"], ["int64-0", "int64-5"],
                  ["int64-5", "float32-5"], ["int64-2x3", "int64-5"])
       for ij in ("ij", "xy")]
    + [row("clone", torch.clone, t) for t in TENSORS + ["bool"]]
    + [row("one-hot", one_hot, t, n)
       for t in ("classes", "int64-point", "int64-5", "int64-0", "int32",
                 "float32-5", "bool")
       for n in (-1, 4, 5, 9, 2)]
    + [row("unique", distinct, t, return_inverse=i, return_counts=c)
       for t in TENSORS + ["bool", "repeated", "signed-zeros"]
       for i in (False, True) for c in (False, True)]
)

print(json.dumps({"inputs": {n: packed(t) for n, t in INPUTS.items()},
                  "cases": ROWS}))
