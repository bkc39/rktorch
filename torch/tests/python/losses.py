"""Every loss over its options, shapes and dtypes: values, dtype and shape, or
"refused"."""
import itertools
import json
import warnings

import torch
import torch.nn.functional as F

from racket_values import case, packed

warnings.simplefilter("ignore")

LINE = [0.5, -1.0, 2.0, 3.5, 4.0, -2.5, 1.0, 0.0, 6.0, 7.0, -3.0, 2.5]
MORE = [1.5, 0.25, -0.5, 3.0, -4.0, 0.75, 1.0, 2.0, 5.5, -1.25, 0.0, 2.25]
CHANCES = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 0.1, 0.9, 0.3]
INDICES = torch.tensor([2, 0, 1, 1])
SHAPES = {"1": (3,), "2": (4, 3), "3": (2, 3, 2), "4": (1, 3, 2, 2)}


def tensor(values, *shape, dtype=torch.float32):
    return torch.tensor(values[:torch.Size(shape).numel()], dtype=dtype).reshape(shape)


INPUTS = {
    "input": tensor(LINE, 4, 3),
    "target": tensor(MORE, 4, 3),
    "input64": tensor(LINE, 4, 3, dtype=torch.float64),
    "half": tensor(LINE, 4, 3, dtype=torch.float16),
    "whole": tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2], 4, 3, dtype=torch.int64),
    "column": tensor(LINE, 4, 1),
    "row": tensor(MORE, 3),
    "four": tensor(MORE, 4),
    "number": torch.tensor(1.5),
    "empty": torch.zeros(0, 3),
    "chances": tensor(CHANCES, 4, 3),
    "more-chances": tensor(CHANCES[::-1], 4, 3),
    "chances64": tensor(CHANCES, 4, 3, dtype=torch.float64),
    "weights": tensor([1.0, 0.5, 2.0], 3),
    "weights64": tensor([1.0, 0.5, 2.0], 3, dtype=torch.float64),
    "half-weights": tensor([1.0, 0.5, 2.0], 3, dtype=torch.float16),
    "whole-weights": tensor([1, 3, 2], 3, dtype=torch.int64),
    "two-weights": tensor([1.0, 0.5], 2),
    "row-weights": tensor([1.0, 0.5, 2.0], 1, 3),
    **{f"logits-{rank}": tensor(LINE, *shape) for rank, shape in SHAPES.items()},
    **{f"chances-{rank}": tensor(CHANCES, *shape) for rank, shape in SHAPES.items()},
    "one-logit": tensor(LINE, 1),
    "classes-0": torch.tensor(2),
    "classes-1": torch.tensor([2]),
    "class-0": torch.tensor([0]),
    "classes-3": torch.tensor([[0, 1], [2, 0]]),
    "classes-4": torch.tensor([[[0, 1], [2, 1]]]),
    "out-of-range": torch.tensor([2, 0, 3, 1]),
    "ignored": torch.tensor([-100, 0, -100, 1]),
    **{f"classes-{d}": INDICES.to(getattr(torch, d))
       for d in ("int64", "uint8", "int8", "int16", "int32", "bool", "float32")},
    "frames": tensor(LINE, 3, 2, 2).log_softmax(2),
    "labels": torch.tensor([[1, 1], [1, 0]]),
}

REDUCTIONS = ("none", "mean", "sum")
POINTWISE = (("mse-loss", F.mse_loss, ({},)),
             ("l1-loss", F.l1_loss, ({},)),
             ("smooth-l1-loss", F.smooth_l1_loss,
              ({}, {"beta": 0}, {"beta": 0.5}, {"beta": 2.0}, {"beta": -1})),
             ("huber-loss", F.huber_loss, ({}, {"delta": 0.5}, {"delta": 0})))
OPERANDS = ("input", "target", "input64", "half", "whole", "column", "row", "four",
            "number", "empty")
BINARY = (("binary-cross-entropy", F.binary_cross_entropy),
          ("binary-cross-entropy-with-logits", F.binary_cross_entropy_with_logits))
CLASSES = (("cross-entropy", F.cross_entropy), ("nll-loss", F.nll_loss))
TARGETS = ("classes-0", "classes-1", "class-0", "classes-3", "classes-4",
           "out-of-range", "ignored", "chances-1", "chances-2", "chances-3",
           "chances-4", "chances64", "whole", "classes-int64", "classes-uint8",
           "classes-int8", "classes-int16", "classes-int32", "classes-bool",
           "classes-float32")


def reduced(op, fn, args, opts=({},), reductions=REDUCTIONS):
    return [case(INPUTS, op, fn, args, reduction=r, **o)
            for r in reductions for o in opts]


def classified(op, fn, input, target):
    """Every option for targets PyTorch takes, and one call for the others."""
    alone = case(INPUTS, op, fn, (input, target))
    if alone["result"] == "refused":
        return [alone]
    return reduced(op, fn, (input, target), [
        {"weight": w, "ignore-index": i}
        for w, i in itertools.product((None, "weights"), (-100, 0, 1))])


CASES = (
    [c for op, fn, opts in POINTWISE for a in OPERANDS for b in OPERANDS
     for c in reduced(op, fn, (a, b), opts)]
    + [c for op, fn, _ in POINTWISE
       for c in reduced(op, fn, ("input", "target"),
                        reductions=("average", "batchmean"))]
    + [c for a in ("input", "input64", "half", "whole", "column", "empty", "number")
       for b in ("chances", "chances64", "row", "whole", "empty", "number")
       for c in reduced("kl-div", F.kl_div, (a, b),
                        ({}, {"log-target?": True}),
                        REDUCTIONS + ("batchmean", "average"))]
    + [c for op, fn in BINARY
       for a in ("chances", "chances64", "input", "half", "whole", "column", "empty")
       for b in ("chances", "more-chances", "chances64", "whole", "row", "empty")
       for c in reduced(op, fn, (a, b), ({}, {"weight": "row"}, {"weight": "target"},
                                         {"weight": "four"}))]
    + reduced("binary-cross-entropy-with-logits", F.binary_cross_entropy_with_logits,
              ("input", "chances"), ({"pos-weight": "weights"},
                                     {"pos-weight": "weights", "weight": "column"},
                                     {"pos-weight": "two-weights"}))
    + [c for op, fn in CLASSES
       for a in ("logits-1", "logits-2", "logits-3", "logits-4", "one-logit", "number")
       for b in TARGETS for c in classified(op, fn, a, b)]
    + [c for op, fn in CLASSES
       for c in reduced(op, fn, ("logits-2", "classes-int64"),
                        ({"weight": "weights64"}, {"weight": "two-weights"},
                         {"weight": "row-weights"}),
                        REDUCTIONS + ("batchmean",))]
    + [c for b in ("chances", "chances64", "classes-int64")
       for c in reduced("cross-entropy", F.cross_entropy, ("logits-2", b), [
           {"weight": w, "label-smoothing": s}
           for w, s in itertools.product(
               ("weights64", "half-weights", "whole-weights", "two-weights",
                "row-weights"), (0, 0.1))])]
    + [c for a, b in (("logits-1", "classes-0"), ("logits-2", "classes-int64"),
                      ("logits-2", "ignored"), ("logits-3", "classes-3"),
                      ("logits-4", "classes-4"), ("logits-2", "chances"),
                      ("logits-3", "chances-3"))
       for c in reduced("cross-entropy", F.cross_entropy, (a, b), [
           {"weight": w, "label-smoothing": s}
           for w, s in itertools.product((None, "weights"), (0, 0.1, 1, 1.5))])]
    + reduced("ctc-loss", F.ctc_loss, ("frames", "labels"), [
        {"input-lengths": [n, 3], "target-lengths": [2, m], "zero-infinity?": z}
        for n, m, z in itertools.product((1, 3), (0, 1), (False, True))],
        REDUCTIONS + ("batchmean",))
)

print(json.dumps({"inputs": {n: packed(t) for n, t in INPUTS.items()},
                  "cases": CASES}))
