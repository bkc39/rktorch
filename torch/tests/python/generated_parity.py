"""PyTorch's half of the generated-op battery (private/parity-oracle.rkt)."""
import math
import warnings
from itertools import chain, cycle, islice

import torch

from parity_rules import NoKernel, Outcome, serve

SCALAR_KINDS = {"scalar", "optional-scalar"}
FLOAT_KINDS = {"double", "optional-double"}
TENSOR_LIST_KINDS = {"tensor-list", "mutable-tensor-list",
                     "optional-tensor-list"}


def number(v):
    return float(v.removesuffix(".0")) if isinstance(v, str) else v


def data(dtype):
    return lambda values: torch.tensor(values, dtype=dtype)


def cycled(dtype, period, *dims):
    values = islice(cycle([number(v) for v in period]), math.prod(dims))
    return torch.tensor(list(values),
                        dtype=getattr(torch, dtype)).reshape(dims)


FORMS = {
    "randn": lambda *dims: torch.randn(dims),
    "rand": lambda *dims: torch.rand(dims),
    "ones": lambda *dims: torch.ones(dims),
    "cycle": cycled,
    "generator": lambda seed: torch.Generator().manual_seed(seed),
    **{name: data(getattr(torch, name))
       for name in ("bool", "float32", "float64", "int32", "int64", "uint8")},
}


def value(kind, spec):
    if spec is False and kind.startswith("optional"):
        return None
    if kind in TENSOR_LIST_KINDS:
        return [value("optional-tensor", s) for s in spec]
    if kind == "scalar-list":
        return [number(s) for s in spec]
    if kind in SCALAR_KINDS:
        return number(spec)
    if kind in FLOAT_KINDS:
        return float(number(spec))
    if kind == "optional-dtype":
        return getattr(torch, spec)
    if isinstance(spec, list) and spec and isinstance(spec[0], str):
        form, *rest = spec
        return FORMS[form](*rest)
    return spec


def elements(v):
    return v if isinstance(v, (list, tuple)) else [v]


def reseed(seed):
    """torch.manual_seed reaches every device and takes 400 times as long."""
    torch.default_generator.manual_seed(seed)


def seeded_values(call, specs):
    """Each argument draws from a seed of its own, so that replacing one
    leaves the others as they were; so does the op."""
    values = []
    for position, ((_, kind, _), spec) in enumerate(
            zip(call["arguments"], specs, strict=True)):
        reseed(position)
        values.append(value(kind, spec))
    reseed(len(values))
    return values


def readable(v):
    if isinstance(v, complex):
        return [readable(v.real), readable(v.imag)]
    if isinstance(v, (bool, int)):
        return int(v)
    if math.isnan(v):
        return "+nan.0"
    if math.isinf(v):
        return "+inf.0" if v > 0 else "-inf.0"
    return v


def described(t):
    if t.layout is not torch.strided or t.is_quantized:
        raise TypeError(f"answers a tensor the Racket side can't read: "
                        f"{t.layout}, {t.dtype}")
    return {"dtype": str(t.dtype).removeprefix("torch."),
            "shape": list(t.shape),
            "values": [readable(v) for v in t.flatten().tolist()]}


def left_alone(t, before):
    if (t.layout, t.dtype, t.shape) != (before.layout, before.dtype,
                                        before.shape):
        return False
    both_nan = (t != t) & (before != before)
    return bool(((t == before) | both_nan).all())


def outcome(call, specs):
    values = seeded_values(call, specs)
    tensors = [[t for t in elements(v) if isinstance(t, torch.Tensor)]
               for v in values]
    copies = [[t.clone() for t in ts] for ts in tensors]
    lone_inputs = all(t.numel() < 2 for t in chain(*tensors))
    named = list(zip(call["arguments"], values))
    base, _, overload = call["op"].partition(".")
    op = getattr(getattr(torch.ops.aten, base), overload or "default")
    returned = op(*[v for (_, _, keyword_only), v in named if not keyword_only],
                  **{name: v for (name, _, keyword_only), v in named
                     if keyword_only})
    if call["inplace"]:
        returned = [] if call["returns"] == 0 else values[0]
    return Outcome(
        results=[described(t) for t in elements(returned)],
        writes=[[False if left_alone(t, copy) else described(t)
                 for t, copy in zip(ts, ts_before)]
                for ts, ts_before in zip(tensors, copies)],
        lone_inputs=lone_inputs)


def run(call, specs):
    try:
        return outcome(call, specs)
    except NotImplementedError as e:
        raise (NoKernel(e) if "Could not run" in str(e) else e)


def repeat_with_fresh_memory_filled(call, specs, first):
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        if outcome(call, specs) != first:
            raise ValueError("answers uninitialised memory")
    finally:
        torch.use_deterministic_algorithms(False)


def import_what_torch_imports_lazily():
    torch.use_deterministic_algorithms(False)


warnings.filterwarnings("ignore")
torch.set_num_threads(1)
import_what_torch_imports_lazily()
serve(run, repeat_with_fresh_memory_filled)
