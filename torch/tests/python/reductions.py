"""Every reduction over dimensions on small tensors: values, dtype and shape,
or "refused"; and the gradients finite differences cannot reach."""
import json
import math
import warnings

import torch

from racket_values import outcome, packed, rkt

warnings.simplefilter("ignore")
NAN = math.nan
INF = math.inf

INPUTS = {
    "grid": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    "ties": torch.tensor([[3.0, 1.0, 3.0], [2.0, 2.0, 1.0]]),
    "nan": torch.tensor([[1.0, NAN, 2.0], [NAN, 0.0, NAN]]),
    "int64": torch.tensor([[7, -2, 7], [0, 5, -9]]),
    "uint8": torch.tensor([[1, 0, 3], [200, 100, 0]], dtype=torch.uint8),
    "bool": torch.tensor([[True, False, False], [False, True, True]]),
    "zero-dim": torch.tensor(2.5),
    "empty": torch.zeros(0, 3),
}
ANY_DIMS = (None, 0, -1, [0, 1], [])
ONE_DIM = (0, -1)
BOTH = (False, True)


def reduced(fn, dims=ANY_DIMS, keep=BOTH, **extras):
    return [({"dim": d, "keepdim": k, **extras}, fn)
            for d in dims for k in keep]


def named(order):
    return order if isinstance(order, str) else rkt(order)


def ordered(fn, key, orders):
    return [case for p in orders
            for case in reduced(
                lambda t, d, k, p=p: fn(t, p, dim=d, keepdim=k),
                **{key: named(p)})]


def corrected(fn):
    return [case for c in (0, 1, 2.5)
            for case in reduced(
                lambda t, d, k, c=c: fn(t, dim=d, correction=c, keepdim=k),
                correction=rkt(c))]


def one_dim(fn, whole):
    return (reduced(lambda t, _d, _k: whole(t), (None,), (False,))
            + reduced(fn, ONE_DIM))


def plain(fn):
    return lambda t, d, k: fn(t, dim=d, keepdim=k)


def typed(fn, dtype, dims):
    return reduced(
        lambda t, d, k: fn(t, dim=d, keepdim=k, dtype=getattr(torch, dtype)),
        dims, dtype=dtype)


ORDERS = (0, 1, 2, 3, INF, -INF)
CASES = {
    "sum": reduced(lambda t, d, k: torch.sum(t, d, keepdim=k))
    + typed(torch.sum, "int64", ANY_DIMS)
    + typed(torch.sum, "float64", ANY_DIMS),
    "mean": reduced(lambda t, d, k: torch.mean(t, d, keepdim=k))
    + typed(torch.mean, "int64", ONE_DIM)
    + typed(torch.mean, "float64", ANY_DIMS),
    "std": corrected(torch.std),
    "var": corrected(torch.var),
    "amax": reduced(plain(torch.amax)),
    "amin": reduced(plain(torch.amin)),
    "all": reduced(plain(torch.all)),
    "tensor-any": reduced(plain(torch.any)),
    "logsumexp": reduced(plain(torch.logsumexp), (0, -1, [0, 1])),
    "prod": one_dim(plain(torch.prod), torch.prod)
    + typed(torch.prod, "float64", ONE_DIM),
    "max": one_dim(lambda t, d, k: tuple(torch.max(t, d, k)), torch.max),
    "min": one_dim(lambda t, d, k: tuple(torch.min(t, d, k)), torch.min),
    "argmax": reduced(plain(torch.argmax), (None, 0, -1)),
    "argmin": reduced(plain(torch.argmin), (None, 0, -1)),
    "cumsum": reduced(lambda t, d, _k: torch.cumsum(t, d), ONE_DIM, (False,)),
    "norm": ordered(torch.norm, "order", ("fro",) + ORDERS),
    "linalg-vector-norm": ordered(torch.linalg.vector_norm, "order", ORDERS),
}


def gradient(fn, values):
    x = torch.tensor(values, requires_grad=True)
    fn(x).sum().backward()
    return {"input": packed(x.detach()), "gradient": packed(x.grad)}


GRADIENTS = {
    "amax": gradient(torch.amax, [1.0, 3.0, 3.0]),
    "amin": gradient(torch.amin, [1.0, 3.0, 1.0]),
    "max": gradient(lambda x: torch.max(x, 0).values, [1.0, 3.0, 3.0]),
    "min": gradient(lambda x: torch.min(x, 0).values, [1.0, 3.0, 1.0]),
    "prod": gradient(torch.prod, [0.0, 2.0, 3.0]),
    "std": gradient(torch.std, [2.0, 2.0, 2.0]),
}

print(json.dumps({
    "inputs": {name: packed(t) for name, t in INPUTS.items()},
    "cases": [{"op": op, "input": name, **arguments,
               "result": outcome(lambda: fn(t, arguments["dim"],
                                            arguments["keepdim"]))}
              for op, cases in CASES.items()
              for arguments, fn in cases
              for name, t in INPUTS.items()],
    "gradients": GRADIENTS,
}))
