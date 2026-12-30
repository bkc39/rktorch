"""Reading and writing through every triple of index specs, and each indexed op
at each index dtype: what is read, whether it is in the tensor's storage, what
the tensor holds after a write, or "refused"."""
import itertools
import json

import torch

from racket_values import outcome, packed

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


def is_mask(spec):
    return isinstance(spec, torch.Tensor) and spec.dtype == torch.bool


# Under a mask PyTorch casts a single element of another dtype, of any rank;
# only one without dimensions is taken here.
def written_values(specs, read):
    if read == "refused":
        return [7]
    shape = read[0]["shape"]
    full = 100 + torch.arange(torch.Size(shape).numel()).reshape(shape)
    same = [7, full, full.unsqueeze(0)]
    single = full.numel() == 1 and any(map(is_mask, specs))
    return same if single else [*same, full.to(torch.float32)]


def indexed(specs):
    t = cube()
    read = outcome(lambda: t[specs])
    shared = (read != "refused" and t[specs].numel() > 0 and
              t[specs].untyped_storage().data_ptr()
              == t.untyped_storage().data_ptr())
    return {"specs": [described(s) for s in specs], "read": read,
            "shared": shared,
            "writes": [written(specs, v) for v in written_values(specs, read)]}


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
}))
