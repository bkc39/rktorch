"""Classify ATen schema entries into the v1 marshalling IR.

The IR admits exactly the signature shapes the hand-written v1 shim
marshals: Tensor, Scalar -> (double, s64, kind), float -> double, int64_t (incl.
SymInt), bool, IntArrayRef -> (s64*, len), TensorList -> (ptr*, len),
and a return of one or more Tensors (several come back through out
pointers beside an integer status). The tranche-2 (#3) additions widen this to
optional Tensor/int/IntArrayRef/ScalarType (marshalled as a NULL pointer
or a sentinel), tranche 4 (#84) to optional Scalar (Scalar's encoding, whose
kind 0 is None), tranche 8 (#210) to optional float (a double plus a presence
flag), in-place ops (a mutable receiver + integer status, the
tr_tensor_sub_ shape), #365 to a list of optional Tensors (Tensor?[],
the TensorList encoding with NULL entries), and #305 to ops that return
nothing and mutate their Tensor lists (Tensor(a!)[], the _foreach_* and
_fused_* families) and to Scalar[] (Scalar's three as arrays). #187 adds a
Tensor[] return aligned with a _foreach_* op's first Tensor[] argument (a
caller-sized out array beside an integer status), a write-annotated Tensor
that is not the receiver (Tensor(b!), a non-const handle), and in-place ops
without a method variant (an at::<base>_ free-function call). #67 adds str and
str? (bytes plus a length, and a presence flag), MemoryFormat? (a code, -1 for
None), and a Tensor[] return whose length only the call knows (an array the
shim allocates). Everything else is skipped with a
reason -- the generator reports skips instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

from torchgen.model import (
    BaseTy,
    BaseType,
    ListType,
    NativeFunction,
    OperatorName,
    OptionalType,
    Variant,
)

# Param kinds (the manifest spells these out for the parity battery).
TENSOR = "tensor"
SCALAR = "scalar"  # at::Scalar: a double, an int64 and a kind (c_api/scalar.h)
DOUBLE = "double"
INT64 = "int64"
BOOL = "bool"
INT_ARRAY = "int-array"
TENSOR_LIST = "tensor-list"
# Optional kinds (tranche 2): a NULL pointer (tensor/int-array) or a
# sentinel (int64 -> has-value flag, dtype -> -1) marshals c10::nullopt.
OPTIONAL_TENSOR = "optional-tensor"
OPTIONAL_INT64 = "optional-int64"
OPTIONAL_INT_ARRAY = "optional-int-array"
OPTIONAL_DTYPE = "optional-dtype"
OPTIONAL_SCALAR = "optional-scalar"
# Tranche 8 (#210): float? -> double + presence flag.
OPTIONAL_DOUBLE = "optional-double"
# Tranche 7 (#153): a tr_generator handle, NULL for the global stream.
OPTIONAL_GENERATOR = "optional-generator"
# #365: Tensor?[] -> (ptr*, len) whose NULL entries are c10::nullopt.
OPTIONAL_TENSOR_LIST = "optional-tensor-list"
# #305: Tensor(a!)[] -> (ptr*, len), updated in place; Scalar[] -> (double*,
# s64*, s64*, len), the three of a Scalar as columns.
MUTABLE_TENSOR_LIST = "mutable-tensor-list"
SCALAR_LIST = "scalar-list"
# #187: Tensor(b!) beside the receiver (found_inf, growth_tracker), a
# non-const handle so its value binds ATen's at::Tensor&.
MUTABLE_TENSOR = "mutable-tensor"
STRING = "string"
OPTIONAL_STRING = "optional-string"
OPTIONAL_MEMORY_FORMAT = "optional-memory-format"


@dataclass(frozen=True)
class Param:
    name: str
    kind: str
    schema_default: str | None = None
    kw_only: bool = False
    fixed_length: int | None = None


@dataclass(frozen=True)
class Op:
    aten_name: str  # e.g. "sum.dim_IntList", "matmul"
    base: str
    c_name: str  # e.g. "tr_gen_sum_dim_intlist"
    racket_name: str  # e.g. "matmul", "sum-dim-intlist"
    python_name: str  # torch.<attr> for the parity battery
    params: tuple[Param, ...]
    shard: str
    # In-place ops mutate params[0] (the `self` receiver) and return an
    # integer status instead of a fresh handle; the C++ body calls the
    # `<base>_` method on the receiver rather than the at::* free function.
    inplace: bool = False
    inplace_view: bool = False
    # It draws or writes, so an out-of-memory retry must not call it twice.
    no_retry: bool = False
    # Tensor return count. More than one switches the C ABI to an integer
    # status plus one `tr_tensor**` out pointer per return; none (a `()`
    # return) is an op that updates its mutable Tensor lists.
    returns: int = 1
    # #187: a Tensor[] return, one output per element of the named
    # Tensor[] argument (ATen's _foreach_* contract), written to a
    # caller-sized out array beside an integer status. `returns` is 1.
    list_return: str | None = None
    list_result: bool = False
    # An in-place op with a method variant calls `recv->value.<base>_`;
    # one without (_amp_update_scale_) calls `at::<base>_(recv->value, ...)`.
    method_variant: bool = True


@dataclass(frozen=True)
class Skip:
    aten_name: str
    cause: str
    detail: str = ""

    @property
    def reason(self) -> str:
        return self.cause + self.detail


RACKET_BASE_NAMES = Path(__file__).with_name("racket-base-names.txt")

_SHARD_LETTERS = ("a", "b", "c", "de", "f", "gh", "ijk", "l", "m", "no", "pq",
                  "r", "s", "tuvwxyz")


_BASE_KINDS = {
    BaseTy.Tensor: TENSOR,
    BaseTy.Scalar: SCALAR,
    BaseTy.float: DOUBLE,
    BaseTy.int: INT64,
    BaseTy.SymInt: INT64,
    BaseTy.bool: BOOL,
    BaseTy.str: STRING,
}


def _int_list(ty) -> bool:
    return (
        isinstance(ty, ListType)
        and isinstance(ty.elem, BaseType)
        and ty.elem.name in (BaseTy.int, BaseTy.SymInt)
    )


def _tensor_list(ty) -> bool:
    return (
        isinstance(ty, ListType)
        and isinstance(ty.elem, BaseType)
        and ty.elem.name is BaseTy.Tensor
    )


def _list_length(ty) -> int | None:
    elem = ty.elem if isinstance(ty, OptionalType) else ty
    return elem.size if _int_list(elem) else None


def _param_kind(ty) -> str | None:
    if isinstance(ty, BaseType):
        return _BASE_KINDS.get(ty.name)
    if isinstance(ty, ListType) and isinstance(ty.elem, BaseType):
        if ty.elem.name in (BaseTy.int, BaseTy.SymInt):
            return INT_ARRAY
        if ty.elem.name is BaseTy.Tensor:
            return TENSOR_LIST
        if ty.elem.name is BaseTy.Scalar:
            return SCALAR_LIST
    if (isinstance(ty, ListType) and isinstance(ty.elem, OptionalType)
            and isinstance(ty.elem.elem, BaseType)
            and ty.elem.elem.name is BaseTy.Tensor):
        return OPTIONAL_TENSOR_LIST
    if isinstance(ty, OptionalType):
        elem = ty.elem
        if isinstance(elem, BaseType):
            if elem.name is BaseTy.Tensor:
                return OPTIONAL_TENSOR
            if elem.name in (BaseTy.int, BaseTy.SymInt):
                return OPTIONAL_INT64
            if elem.name is BaseTy.ScalarType:
                return OPTIONAL_DTYPE
            if elem.name is BaseTy.Scalar:
                return OPTIONAL_SCALAR
            if elem.name is BaseTy.float:
                return OPTIONAL_DOUBLE
            if elem.name is BaseTy.Generator:
                return OPTIONAL_GENERATOR
            if elem.name is BaseTy.str:
                return OPTIONAL_STRING
            if elem.name is BaseTy.MemoryFormat:
                return OPTIONAL_MEMORY_FORMAT
        if _int_list(elem):
            return OPTIONAL_INT_ARRAY
    return None


def _c_name(aten_name: str) -> str:
    return "tr_gen_" + aten_name.replace(".", "_").lower()


def targeted(f: NativeFunction) -> bool:
    name = str(f.func.name)
    return not (f.func.arguments.out or name.startswith("_")
                or "backward" in name)


@cache
def racket_base_names() -> frozenset[str]:
    return frozenset(RACKET_BASE_NAMES.read_text().split())


def _callable(name: OperatorName) -> str:
    return str(name.name).removesuffix("_" if name.name.inplace else "")


def shard_of(base: str) -> str:
    name = base.lstrip("_")
    if name.startswith("special_"):
        return "special"
    letters = next(run for run in _SHARD_LETTERS if name[0] in run)
    return letters if len(letters) == 1 else f"{letters[0]}_{letters[-1]}"


def racket_name(name: OperatorName, racket_base: frozenset[str]) -> str:
    words = [_callable(name).lstrip("_")]
    if name.overload_name:
        words.append(name.overload_name)
    plain = "-".join(words).lower().replace("_", "-")
    bang = "!" if name.name.inplace else ""
    if plain + bang in racket_base:
        return f"{plain}-tensor{bang}"
    return plain + bang


def no_retry(f: NativeFunction) -> bool:
    if f.func.name.name.inplace:
        return False
    return ("nondeterministic_seeded" in f.tags
            or any(a.name == "running_mean"
                   for a in f.func.arguments.flat_non_out))


def classify(f: NativeFunction) -> Op | Skip:
    func = f.func
    aten_name = str(func.name)

    def skip(cause: str, detail: str = "") -> Skip:
        return Skip(aten_name, cause, detail)

    if func.arguments.out:
        return skip("out variant")
    if func.name.name.dunder_method:
        return skip("dunder op")
    inplace = func.name.name.inplace
    rets = func.returns
    list_rets = [r for r in rets if _tensor_list(r.type)]
    if list_rets and len(rets) > 1:
        return skip("Tensor[] beside other returns")
    aligned = bool(
        list_rets
        and func.name.name.base.startswith("_foreach_")
        and func.arguments.flat_non_out
        and _tensor_list(func.arguments.flat_non_out[0].type)
    )
    if not list_rets and not all(
        isinstance(r.type, BaseType) and r.type.name is BaseTy.Tensor
        for r in rets
    ):
        return skip("return is not one or more Tensors")
    if not rets and not (inplace and Variant.function in f.variants):
        return skip("returns nothing and is not an in-place free function")
    if inplace and (list_rets or len(rets) > 1):
        return skip("in-place op with several returns")

    # Functional ops are emitted as at::<base> free-function calls, so they
    # must expose the function variant. In-place ops are emitted as a method
    # call on the mutable receiver when they have the method variant, so no
    # torch.* free function is needed; the few without one
    # (_amp_update_scale_) call the at::<base>_ free function instead.
    if not inplace and Variant.function not in f.variants:
        return skip("method-only op", ": the C++ shim calls at::* free "
                    "functions and the parity battery calls torch.*")

    params: list[Param] = []
    kw_only = {a.name for a in func.arguments.flat_kwarg_only}
    for i, a in enumerate(func.arguments.flat_non_out):
        kind = _param_kind(a.type)
        if kind is None:
            return skip(f"argument of type {a.type}", f": {a.name}")
        written = a.annotation is not None and a.annotation.is_write
        if kind == TENSOR_LIST and written:
            kind = MUTABLE_TENSOR_LIST
        if kind == TENSOR and written and not (inplace and i == 0):
            kind = MUTABLE_TENSOR
        params.append(Param(a.name, kind, a.default, a.name in kw_only,
                            _list_length(a.type)))

    receiver = MUTABLE_TENSOR_LIST if not rets else TENSOR
    if inplace and not (params and params[0].kind == receiver):
        return skip("in-place op without a receiver as the first argument")
    if rets and any(p.kind == MUTABLE_TENSOR_LIST for p in params):
        return skip("mutates a Tensor list and returns Tensors")
    if (not inplace or list_rets) and any(
            p.kind == MUTABLE_TENSOR for p in params):
        return skip("mutates a Tensor argument and is not in-place")

    base = _callable(func.name)
    return Op(
        aten_name=aten_name,
        base=base,
        c_name=_c_name(aten_name),
        racket_name=racket_name(func.name, racket_base_names()),
        # the full overload path, so the parity battery calls the explicit
        # torch.ops.aten.<base>.<overload> (e.g. sum.dim_IntList) instead of
        # relying on arg-count overload disambiguation. For an in-place op
        # this already carries the trailing-underscore base (add_.Tensor).
        python_name=aten_name,
        params=tuple(params),
        shard=shard_of(base),
        inplace=inplace,
        inplace_view=inplace and "inplace_view" in f.tags,
        no_retry=no_retry(f),
        returns=len(rets),
        list_return=params[0].name if aligned else None,
        list_result=bool(list_rets) and not aligned,
        method_variant=Variant.method in f.variants,
    )
