"""Reading and writing through every triple of index specs, each number through
each kind of index, and each indexed op at each index dtype and over shapes:
what is read, whether it is in the tensor's storage, what the tensor holds after
a write, or "refused"."""
import itertools
import json
import math

import torch

from racket_values import outcome, packed, rkt

SPECS = [
    1, -3, slice(1, None, 1), slice(None, None, 2), None, ...,
    [0, 1], [-1],
    torch.tensor([[0, 1], [1, 0]]), torch.tensor([1, -1], dtype=torch.int32),
    torch.tensor(1),
    torch.tensor([True, False]), torch.tensor([False, True, True]),
    torch.tensor([[True, False, True], [False, False, True]]),
]
DTYPES = ["int64", "int32", "int16", "int8", "uint8", "bool"]


def cube():
    return torch.arange(24).reshape(2, 3, 4)


def described(spec):
    if isinstance(spec, slice):
        return {"slice": [spec.start, spec.stop, spec.step or 1]}
    if isinstance(spec, torch.Tensor):
        return packed(spec)
    return "..." if spec is ... else spec


def after_writing(specs, v):
    t = cube()
    t[specs] = v
    return t


def written(specs, v):
    return {"value": v if isinstance(v, int) else packed(v),
            "result": outcome(lambda: after_writing(specs, v))}


def written_values(read):
    if read == "refused":
        return [7]
    shape = read[0]["shape"]
    full = 100 + torch.arange(torch.Size(shape).numel()).reshape(shape)
    return [7, full, full.unsqueeze(0), full.to(torch.float32),
            torch.tensor([7.5]), torch.tensor(7.5)]


def indexed(specs):
    t = cube()
    read = outcome(lambda: t[specs])
    shared = (read != "refused" and t[specs].numel() > 0 and
              t[specs].untyped_storage().data_ptr()
              == t.untyped_storage().data_ptr())
    return {"specs": [described(s) for s in specs], "read": read,
            "shared": shared,
            "writes": [written(specs, v) for v in written_values(read)]}


def on_copy(fn):
    return lambda t, *args: fn(t.clone(), *args)


T = torch.Tensor
M = torch.arange(6.0).reshape(2, 3)
ONES = torch.ones(2, 3)
BY_VECTOR = {
    "index-select": lambda i: M.index_select(0, i),
    "index-add!": lambda i: on_copy(T.index_add_)(M, 0, i, ONES),
    "index-copy!": lambda i: on_copy(T.index_copy_)(M, 0, i, ONES),
    "index-fill!": lambda i: on_copy(T.index_fill_)(M, 0, i, 9),
    "tensor-ref": lambda i: M[i],
    "tensor-ref-pair": lambda i: M[i, i],
    "tensor-ref!": lambda i: on_copy(T.index_put_)(M, [i], torch.tensor(9.0)),
    "take": lambda i: M.take(i),
    "one-hot": lambda i: torch.nn.functional.one_hot(i, 2),
    "repeat-interleave": lambda i: M.repeat_interleave(i, 0),
}
BY_MATRIX = {
    "gather": lambda i: M.gather(1, i),
    "scatter": lambda i: M.scatter(1, i, ONES),
    "scatter!": lambda i: on_copy(T.scatter_)(M, 1, i, 9),
    "scatter-add!": lambda i: on_copy(T.scatter_add_)(M, 1, i, ONES),
    "take-along-dim": lambda i: M.take_along_dim(i, 1),
}


NUMBERS = [
    True, False, 0, 1, -1, 2.5, -0.5, 127, 127.5, 128, -128.5, 255, 255.5, 256,
    -255, -256, 300.0, 65519.0, 65519.9999999, 65520.0, 70000, -1e9, 3.39e38,
    3.395e38, 3.4028235677973366e38, 1e39, -2**63, math.inf, math.nan,
]
NUMBER_DTYPES = [*DTYPES, "float16", "bfloat16", "float32", "float64"]
PLACES = {"position": 0, "slice": slice(0, 1), "all": ..., "vector": [0],
          "mask": torch.tensor([True, False])}


def assigned(t, index, v):
    t[index] = v
    return t


def of_numbers():
    """A number through each kind of index, and the same as a tensor of one
    element through a mask."""
    for d in NUMBER_DTYPES:
        for v in NUMBERS:
            def zeros():
                return torch.zeros(2, dtype=getattr(torch, d))
            writes = {name: (lambda i=i: assigned(zeros(), i, v))
                      for name, i in PLACES.items()}
            writes["scatter"] = lambda: zeros().scatter(
                0, torch.tensor([0]), v)
            writes["one-element"] = lambda: assigned(
                zeros(), PLACES["mask"], torch.tensor([v]))
            for name, write in writes.items():
                yield {"write": name, "dtype": d,
                       "number": v if isinstance(v, bool) else rkt(v),
                       "result": outcome(write)}


RANKS = [(), (1,), (3,), (0,), (1, 1), (2, 3), (0, 3), (0, 0, 0)]


def by_shape():
    for target, index, source in itertools.product(RANKS, repeat=3):
        t, s = torch.zeros(target), torch.ones(source)
        i = torch.zeros(index, dtype=torch.int64)
        for op, fn in {"scatter": lambda: t.scatter(0, i, s),
                       "scatter-number": lambda: t.scatter(-1, i, 9),
                       "scatter-add!": lambda: t.clone().scatter_add_(0, i, s),
                       "gather": lambda: t.gather(0, i)}.items():
            yield {"op": op, "shapes": [target, index, source],
                   "result": outcome(fn)}


def triples():
    """Without a second `...`, which PyTorch takes and NumPy refuses."""
    return [specs for n in (1, 2, 3)
            for specs in itertools.product(SPECS, repeat=n)
            if sum(s is ... for s in specs) < 2]


# PyTorch reads a uint8 index as a mask, with a deprecation warning.
def by_dtype(ops, index):
    return [{"op": op, "index": packed(index.to(getattr(torch, d))),
             "result": outcome(lambda: fn(index.to(getattr(torch, d))))}
            for op, fn in ops.items() for d in DTYPES
            if not (d == "uint8" and op.startswith("tensor-ref"))]


print(json.dumps({
    "indexed": [indexed(specs) for specs in triples()],
    "by-dtype": by_dtype(BY_VECTOR, torch.tensor([1, 0]))
    + by_dtype(BY_MATRIX, torch.tensor([[1], [0]])),
    "numbers": list(of_numbers()),
    "by-shape": list(by_shape()),
}))
