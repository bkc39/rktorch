"""t.grad_fn.name() for a tensor made each way the Racket test makes one, or
None where t.grad_fn is None."""
import json

import torch


def name(t):
    return None if t.grad_fn is None else t.grad_fn.name()


def leaf():
    return torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)


def moved_under(t):
    view = t.view(-1)
    t.mul_(2)
    return view


x = leaf()
with torch.no_grad():
    unrecorded = x * x
CASES = {
    "leaf": x,
    "untracked": x.detach(),
    "of-untracked": x.detach() * 2,
    "no-grad": unrecorded,
    "detached": (x * x).detach(),
    "add": x + x,
    "add-number": x + 1,
    "mul": x * x,
    "mean": x.mean(),
    "matmul": x @ x,
    "matmul-vector": x @ torch.ones(2),
    "view": x.view(-1),
    "transpose": x.transpose(0, 1),
    "sum": x.sum(),
    "sum-dim": x.sum(1),
    "mean-dim": x.mean((0, 1)),
    "max-dim": x.max(1).values,
    "prod-dim": x.prod(0),
    "std": x.std(),
    "amax": x.amax(1),
    "norm": x.norm(),
    "round-decimals": x.round(decimals=1),
    "in-place": (x * x).sub_(x.detach()),
    "in-place-number": (x * x).mul_(3),
    "view-of-changed": moved_under(x * 1),
    "to-float64": x.to(torch.float64),
}
print(json.dumps({key: name(t) for key, t in CASES.items()}))
