"""PyTorch's half of the generated-op battery (private/parity-oracle.rkt)."""
import math
import warnings
from functools import cache
from itertools import chain, cycle, islice

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from parity_rules import NoKernel, Outcome, Undefined, serve, with_swap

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
    "complex": lambda re, im: torch.complex(tensor(re), tensor(im)),
    "conj": lambda of: tensor(of).conj(),
    "imag": lambda of: tensor(of).imag,
    "generator": lambda seed: torch.Generator().manual_seed(seed),
    **{name: data(getattr(torch, name))
       for name in ("bool", "bfloat16", "float16", "float32", "float64", "int8",
                    "int16", "int32", "int64", "uint8")},
}


def tensor(spec):
    form, *rest = spec
    return FORMS[form](*rest)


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
    if kind in ("optional-dtype", "optional-memory-format"):
        return getattr(torch, spec.replace("-", "_"))
    if isinstance(spec, list) and spec and isinstance(spec[0], str):
        return tensor(spec)
    return spec


def elements(v):
    return v if isinstance(v, (list, tuple)) else [v]


def reseed(seed):
    """torch.manual_seed reaches every device and takes 400 times as long."""
    torch.default_generator.manual_seed(seed)


@cache
def seeded_state(seed):
    reseed(seed)
    return torch.default_generator.get_state()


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


def tensors_of(values):
    return [[t for t in elements(v) if isinstance(t, torch.Tensor)]
            for v in values]


def called(call, values):
    values = with_swap(call, values)
    named = list(zip(call["arguments"], values))
    base, _, overload = call["op"].partition(".")
    op = getattr(getattr(torch.ops.aten, base), overload or "default")
    returned = op(*[v for (_, _, keyword_only), v in named if not keyword_only],
                  **{name: v for (name, _, keyword_only), v in named
                     if keyword_only})
    if call["inplace"]:
        returned = [] if call["returns"] == 0 else values[0]
    return elements(returned)


def share_storage(t, other):
    return bool(t.numel()) and (t.untyped_storage().data_ptr()
                                == other.untyped_storage().data_ptr())


def outcome(call, specs, placed=lambda values: values):
    values = placed(seeded_values(call, specs))
    tensors = tensors_of(values)
    copies = [[t.clone() for t in ts] for ts in tensors]
    lone_inputs = all(t.numel() < 2 for t in chain(*tensors))
    returned = called(call, values)
    drawn = torch.default_generator.get_state()
    return Outcome(
        results=[described(t) for t in returned],
        writes=[[False if left_alone(t, copy) else described(t)
                 for t, copy in zip(ts, ts_before)]
                for ts, ts_before in zip(tensors, copies)],
        lone_inputs=lone_inputs,
        shares=[[i for i, argument in enumerate(chain(*tensors))
                 if share_storage(t, argument)] for t in returned],
        draws=not torch.equal(drawn, seeded_state(len(values))))


def run(call, specs):
    try:
        return outcome(call, specs)
    except NotImplementedError as e:
        raise (NoKernel(e) if "Could not run" in str(e) else e)


NAN = float("nan")
BEYOND = 1024


def before_nans(v):
    if isinstance(v, list):
        return [before_nans(x) for x in v]
    if not (isinstance(v, torch.Tensor) and v.is_floating_point()
            and not v.is_neg()):
        return v
    room = torch.full((v.numel() + BEYOND,), NAN, dtype=v.dtype)
    room[:v.numel()] = v.flatten()
    return room[:v.numel()].view(v.shape).data


def leave_finite_values_in_freed_memory(first):
    described_tensors = [*first.results, *filter(None, chain(*first.writes))]
    sizes = [*range(1, 257), *(len(t["values"]) for t in described_tensors)]
    filled = [torch.ones(size) for size in sizes for _ in range(8)]
    del filled


def holds_nan(first):
    return any("+nan.0" in t["values"] for t in
               [*first.results, *filter(None, chain(*first.writes))])


def repeat_with_other_memory(call, specs, first):
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        repeated = outcome(call, specs)
        beside_nans = outcome(call, specs, placed=before_nans)
    finally:
        torch.use_deterministic_algorithms(False)
    if holds_nan(first) and repeated == first:
        leave_finite_values_in_freed_memory(first)
        repeated = outcome(call, specs)
    if repeated != first:
        raise Undefined("answers uninitialised memory")
    if beside_nans != first:
        raise Undefined("reads past the end of an argument")


class Kernels(TorchDispatchMode):
    def __init__(self, tensors):
        super().__init__()
        self.names = {id(t): ["argument", i] for i, t in enumerate(tensors)}
        self.kept = tensors
        self.calls = []

    def named(self, v):
        if isinstance(v, torch.Tensor):
            return self.names.get(id(v)) or described(v)
        if isinstance(v, (list, tuple)):
            return [self.named(x) for x in v]
        return repr(v)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.calls.append([str(func), self.named(args), sorted(kwargs),
                           self.named([kwargs[k] for k in sorted(kwargs)])])
        returned = func(*args, **kwargs)
        for i, t in enumerate(elements(returned)):
            if isinstance(t, torch.Tensor):
                self.names.setdefault(id(t), ["result", len(self.calls), i])
                self.kept.append(t)
        return returned


def dispatched(call, specs):
    values = seeded_values(call, specs)
    kernels = Kernels([*chain(*tensors_of(values))])
    with kernels:
        called(call, values)
    return kernels.calls


def import_what_torch_imports_lazily():
    torch.use_deterministic_algorithms(False)


warnings.filterwarnings("ignore")
torch.set_num_threads(1)
import_what_torch_imports_lazily()
serve(run, repeat_with_other_memory, dispatched)
