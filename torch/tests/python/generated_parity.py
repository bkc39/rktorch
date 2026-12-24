"""PyTorch's half of the generated-op battery (private/parity-oracle.rkt).

stdin: a JSON list of cases, each an op and groups of [base, alternates]
argument lists. stdout: one JSON line per case, flushed, so that a crash names
its op: the first alternate PyTorch accepts whose results differ from its
base's (with no base, that are not weak), else the first it accepts, else the
first error."""
import json
import math
import signal
import sys
import warnings

import torch

FLOAT_KINDS = {"scalar", "double", "optional-scalar", "optional-double"}
TENSOR_LIST_KINDS = {"tensor-list", "mutable-tensor-list",
                     "optional-tensor-list"}


def number(v):
    return float(v.removesuffix(".0")) if isinstance(v, str) else v


def nonfinite(*dims):
    t = torch.randn(dims)
    t.view(-1)[:3] = torch.tensor([math.inf, -math.inf, math.nan])
    return t


def data(dtype):
    return lambda values: torch.tensor(values, dtype=dtype)


FORMS = {
    "randn": lambda *dims: torch.randn(dims),
    "rand": lambda *dims: torch.rand(dims),
    "ones": lambda *dims: torch.ones(dims),
    "nonfinite": nonfinite,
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
        return [float(number(s)) for s in spec]
    if kind in FLOAT_KINDS:
        return float(number(spec))
    if kind == "optional-dtype":
        return getattr(torch, spec)
    if isinstance(spec, list) and spec and isinstance(spec[0], str):
        form, *rest = spec
        return FORMS[form](*rest)
    return spec


def flattened(values):
    return [t for v in values
            for t in (v if isinstance(v, (list, tuple)) else [v])]


def run(case, candidate):
    torch.manual_seed(0)
    values = [value(kind, spec)
              for (_, kind, _), spec in zip(case["arguments"], candidate,
                                            strict=True)]
    positional, keywords, mutated = [], {}, []
    for (name, kind, keyword_only), v in zip(case["arguments"], values):
        if keyword_only:
            keywords[name] = v
        else:
            positional.append(v)
        if kind.startswith("mutable"):
            mutated.append(v)
    base, _, overload = case["op"].partition(".")
    op = getattr(getattr(torch.ops.aten, base), overload or "default")
    answer = op(*positional, **keywords)
    if case["inplace"]:
        answer = [] if case["returns"] == 0 else values[0]
    return flattened([answer, *mutated])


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


def answers(case, candidate):
    return [described(t) for t in run(case, candidate)]


def reads_uninitialised_memory(case, candidate, results):
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        return answers(case, candidate) != results
    finally:
        torch.use_deterministic_algorithms(False)


def weakness(results):
    values = [json.dumps(v) for r in results for v in r["values"]]
    if not values:
        return "empty"
    if all('"' in v for v in values):
        return "non-finite"
    if len(values) > 1 and len(set(values)) == 1:
        return "one value"
    return False


def lacks_a_kernel(e):
    return isinstance(e, NotImplementedError) and "Could not run" in str(e)


def answer(case):
    fallback, error = None, None
    for g, (base, alternates) in enumerate(case["groups"]):
        try:
            unmoved = base and answers(case, base)
        except Exception:
            continue
        for i, candidate in enumerate(alternates):
            try:
                results = answers(case, candidate)
                if not base and reads_uninitialised_memory(case, candidate,
                                                           results):
                    raise ValueError("answers uninitialised memory")
            except Exception as e:
                error = error or (f"{type(e).__name__}: "
                                  f"{str(e).partition(chr(10))[0]}")
                if lacks_a_kernel(e):
                    return {"error": error}
                continue
            weak, moved = weakness(results), base and results != unmoved
            found = {"group": g, "index": i, "results": results,
                     "weak": weak, "moved": moved}
            if moved if base else not weak:
                return found
            fallback = fallback or found
    return fallback or {"error": error or "no candidate"}


CPU_SECONDS_PER_CASE = 10

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
for case in json.load(sys.stdin):
    signal.setitimer(signal.ITIMER_PROF, CPU_SECONDS_PER_CASE)
    print(json.dumps(answer(case)), flush=True)
