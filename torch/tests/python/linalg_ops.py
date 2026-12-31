"""Linear algebra and einsum over dtypes, batches and mismatched shapes: values,
dtype and shape, or "refused"."""
import itertools
import json

import torch

from racket_values import case, packed

BATCH = [[[2.0, 1.0], [1.0, 3.0]], [[1.0, -2.0], [0.5, 4.0]],
         [[-3.0, 0.5], [1.0, 1.0]]]

INPUTS = {
    "square64": torch.tensor(BATCH[0], dtype=torch.float64),
    "square32": torch.tensor(BATCH[0]),
    "half": torch.tensor(BATCH[0], dtype=torch.float16),
    "batch64": torch.tensor(BATCH, dtype=torch.float64),
    "batch32": torch.tensor(BATCH),
    "deep64": torch.tensor([[BATCH[0]], [BATCH[1]]], dtype=torch.float64),
    "none64": torch.zeros(0, 0, dtype=torch.float64),
    "wide64": torch.tensor([[3.0, 1.0, 1.0], [-1.0, 3.0, 1.0]],
                           dtype=torch.float64),
    "wide32": torch.tensor([[3.0, 1.0, 1.0], [-1.0, 3.0, 1.0]]),
    "rows0": torch.zeros(0, 3),
    "wide-int": torch.tensor([[1, 2, 3], [4, 5, 6]]),
    "tall-int": torch.tensor([[1, 0], [-1, 2], [3, 1]]),
    "one-row-int": torch.tensor([[2, -1, 7]]),
    "pairs-int": torch.arange(12).reshape(2, 2, 3),
    "threes-int": torch.arange(12).reshape(2, 3, 2),
    "one-batch": torch.ones(1, 2, 2),
    "vector2-64": torch.tensor([1.0, 2.0], dtype=torch.float64),
    "vector2-32": torch.tensor([1.0, 2.0]),
    "vector3-32": torch.tensor([0.5, -1.0, 2.0]),
    "vector2-int": torch.tensor([3, -4]),
    "vector3-int": torch.tensor([3, -4, 5]),
    "vectors64": torch.tensor([[1.0, 2.0], [0.0, -1.0], [4.0, 4.0]],
                              dtype=torch.float64),
    "flags": torch.tensor([True, False, True]),
    "zero-dim": torch.tensor(2.5),
}
MATRICES = ("square64", "square32", "half", "batch64", "batch32", "deep64",
            "none64", "wide64", "wide32", "wide-int")
SIDES = ("square64", "batch64", "vector2-64", "vectors64", "wide64", "deep64",
         "vector2-32", "square32", "zero-dim", "vector3-32", "none64")


def rebuilt(a):
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    return (u * s[..., None, :]) @ vh


def singular_values(a):
    return torch.linalg.svd(a).S


def einsum(equation, operands):
    return torch.einsum(equation, *operands)


EQUATIONS = [
    ("ij,jk->ik", ["wide-int", "tall-int"]),
    ("ij,jk->ik", ["wide32", "tall-int"]),
    ("ii", ["square64"]), ("ii", ["wide-int"]), ("ii->i", ["square64"]),
    ("ij->ji", ["wide-int"]), ("ij->", ["wide-int"]), ("ba", ["wide-int"]),
    ("i,j", ["vector2-int", "vector3-int"]),
    ("bij,bjk->bik", ["pairs-int", "threes-int"]),
    ("bij,bjk", ["pairs-int", "threes-int"]),
    ("...ij->...ji", ["pairs-int"]), ("...ij->...ji", ["wide-int"]),
    ("...ij,...jk->...ik", ["pairs-int", "tall-int"]),
    ("...", ["pairs-int"]), ("i...->...", ["pairs-int"]),
    ("...i,...i", ["wide-int", "one-row-int"]),
    (" i j , j -> i ", ["wide-int", "vector3-int"]),
    ("aB", ["wide-int"]), ("aB,Bc->Ac", ["wide-int", "tall-int"]),
    ("Aa,aB", ["wide-int", "tall-int"]),
    ("", ["zero-dim"]), (",i->i", ["zero-dim", "vector3-32"]),
    ("->", ["zero-dim"]), ("i->ii", ["vector3-int"]),
    ("i,i->i", ["vector3-32", "vector3-32"]),
    ("ij,j,i", ["wide-int", "vector3-int", "vector2-int"]),
    ("ij,ij->i", ["wide-int", "one-row-int"]),
    ("ij,jk", ["wide-int", "wide-int"]),
    ("i.j", ["wide-int"]), ("i\tj", ["wide-int"]), ("i1", ["wide-int"]),
    ("......ij", ["wide-int"]), ("ij->ji->ij", ["wide-int"]),
    ("i", ["wide-int"]), ("ijk", ["wide-int"]), ("...ijk", ["wide-int"]),
    ("ij,j", ["wide-int"]), ("ij", ["wide-int", "wide-int"]), ("i", []),
    ("ii", ["one-row-int"]), ("ij->ik", ["wide-int"]),
    ("i,i", ["vector3-int", "flags"]), ("ij,j->i", ["rows0", "vector3-32"]),
    ("...,...->...", ["pairs-int", "vector3-32"]),
    ("...i,...i->i", ["pairs-int", "wide32"]),
    ("...i,...i->i", ["wide-int", "vector3-32"]),
    ("i,ij,j->j", ["vector2-int", "wide32", "vector3-int"]),
    ("i,ij,j", ["vector2-int", "wide32", "vector3-int"]),
]
MIXED_EQUATIONS = [
    ("ij,ij->ij", "wide", "wide"), ("ij,ij", "wide", "wide"),
    ("ij,ij->i", "wide", "wide"), ("ij,ij->i", "wide", "row"),
    ("ij,j->ij", "wide", "vector"), ("ij,j->j", "wide", "vector"),
    ("ij,j->i", "wide", "vector"), ("ij,j", "wide", "vector"),
    ("ij,j->", "wide", "vector"), ("i,j", "vector", "vector"),
    ("i,j->", "vector", "vector"), ("ij,j->i", "none", "vector"),
    ("ij,j->", "none", "vector"), ("...j,j", "wide", "vector"),
    ("...j,...j->...", "wide", "wide"), ("...j,...j->j", "wide", "wide"),
    ("...j,...j->...j", "wide", "vector"),
]
MIXED_SHAPES = {"wide": (2, 3), "row": (1, 3), "vector": (3,), "none": (0, 3)}
MIXED_DTYPES = ("float32", "float64", "int64", "uint8", "bool")
INPUTS |= {f"{name}-{dtype}": torch.ones(shape, dtype=getattr(torch, dtype))
           for name, shape in MIXED_SHAPES.items() for dtype in MIXED_DTYPES}

CASES = (
    [case(INPUTS, "bmm", torch.bmm, args) for args in itertools.product(
        ("batch64", "batch32", "pairs-int", "threes-int", "one-batch",
         "wide-int"), repeat=2)]
    + [case(INPUTS, "outer", torch.outer, args) for args in itertools.product(
        ("vector2-64", "vector3-32", "vector2-int", "flags", "zero-dim",
         "wide-int"), repeat=2)]
    + [case(INPUTS, "linalg-cross", torch.linalg.cross, args)
       for args in itertools.product(
           ("wide32", "wide-int", "one-row-int", "vector3-32", "vector2-64",
            "rows0", "tall-int", "zero-dim"), repeat=2)]
    + [case(INPUTS, "linalg-cross",
            lambda a, b, dim: torch.linalg.cross(a, b, dim=dim), (*args, dim))
       for args in (("tall-int", "tall-int"), ("wide-int", "one-row-int"),
                    ("vector3-32", "vector3-32"))
       for dim in (0, 1, -1, -2, 2)]
    + [case(INPUTS, op, fn, (name,)) for name in MATRICES
       for op, fn in (("linalg-det", torch.linalg.det),
                      ("linalg-inv", torch.linalg.inv))]
    + [case(INPUTS, op, fn, (name,)) for name in MATRICES + ("rows0",)
       for op, fn in (("singular-values", singular_values),
                      ("rebuilt", rebuilt))]
    + [case(INPUTS, "linalg-solve", torch.linalg.solve, (a, b), **opts)
       for a in ("square64", "batch64", "square32", "wide64", "none64",
                 "deep64")
       for b in SIDES for opts in ({}, {"left?": False})]
    + [case(INPUTS, "einsum", einsum, (equation, operands))
       for equation, operands in EQUATIONS]
    + [case(INPUTS, "einsum", einsum, (equation, [f"{a}-{d}", f"{b}-{e}"]))
       for equation, a, b in MIXED_EQUATIONS
       for d, e in itertools.product(MIXED_DTYPES, repeat=2)]
)

print(json.dumps({"inputs": {n: packed(t) for n, t in INPUTS.items()},
                  "cases": CASES}))
