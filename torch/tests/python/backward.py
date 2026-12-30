"""Tensor.backward with a gradient and a retained graph.

"passes" differentiates (a @ b)**2 + b.sum() once per gradient, keeping the
graph on every pass but the last, and records both gradients after each pass
and whether one pass more is refused. "views" records the leaf's gradient and
the gradient handed in, which a path of views alone makes one storage.
"shapes" records whether an output's shape takes a gradient's."""
import json
import random

import torch

rng = random.Random(0)


def integers(rows, columns):
    return [[float(rng.randint(-4, 4)) for _ in range(columns)]
            for _ in range(rows)]


def refused(call):
    try:
        call()
    except RuntimeError:
        return True
    return False


def passes(gradient_dtype):
    rows, columns = rng.randint(1, 4), rng.randint(1, 4)
    left, right = integers(rows, 3), integers(3, columns)
    gradients = [integers(rows, columns) for _ in range(3)]
    a = torch.tensor(left, requires_grad=True)
    b = torch.tensor(right, requires_grad=True)
    product = a @ b
    y = product * product + b.sum()
    after = []
    for i, g in enumerate(gradients):
        given = torch.tensor(g).to(getattr(torch, gradient_dtype))
        y.backward(given, retain_graph=i < 2)
        after.append([a.grad.flatten().tolist(), b.grad.flatten().tolist(),
                      str(a.grad.dtype).removeprefix("torch.")])
    return {"dtype": gradient_dtype, "a": left, "b": right,
            "gradients": gradients, "after": after,
            "released": refused(lambda: y.backward(given))}


def views():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    g = torch.ones(4)
    held = []
    for _ in range(3):
        x.view(-1).backward(g, retain_graph=True)
        held.append([x.grad.flatten().tolist(), g.tolist()])
    return held


def takes(output, gradient):
    y = torch.ones(output, requires_grad=True) * 2
    return not refused(lambda: y.backward(torch.ones(gradient)))


SHAPES = [[], [1], [2], [1, 2], [2, 1], [2, 2]]
print(json.dumps({
    "passes": [passes(d) for d in ["float32", "float64", "int64"] * 4],
    "views": views(),
    "shapes": [[y, g, takes(y, g)] for y in SHAPES for g in SHAPES],
}))
