"""Emit the status-contract gtests: every slot a shim must guard, passed bad
one at a time beside otherwise valid arguments. The faults below are listed
by argument kind and not taken from emit_cpp, so a guard lost there fails
here."""

from __future__ import annotations

from dataclasses import dataclass

from .emit_cpp import BANNER, emit_target_sources
from .ir import (
    BOOL,
    DOUBLE,
    INT64,
    INT_ARRAY,
    MUTABLE_TENSOR,
    MUTABLE_TENSOR_LIST,
    OPTIONAL_DOUBLE,
    OPTIONAL_DTYPE,
    OPTIONAL_GENERATOR,
    OPTIONAL_INT64,
    OPTIONAL_INT_ARRAY,
    OPTIONAL_MEMORY_FORMAT,
    OPTIONAL_SCALAR,
    OPTIONAL_STRING,
    OPTIONAL_TENSOR,
    OPTIONAL_TENSOR_LIST,
    SCALAR,
    SCALAR_LIST,
    STRING,
    TENSOR,
    TENSOR_LIST,
    Op,
    Param,
)

_VALID = {
    TENSOR: "tensor",
    MUTABLE_TENSOR: "tensor",
    OPTIONAL_TENSOR: "nullptr",
    SCALAR: "1.0, 0, TR_SCALAR_REAL",
    DOUBLE: "1.0",
    INT64: "1",
    BOOL: "false",
    INT_ARRAY: "dims.data(), 1",
    TENSOR_LIST: "tensors.data(), 1",
    OPTIONAL_TENSOR_LIST: "tensors.data(), 1",
    MUTABLE_TENSOR_LIST: "tensors.data(), 1",
    SCALAR_LIST: "reals.data(), integers.data(), kinds.data(), 1",
    OPTIONAL_INT64: "0, false",
    OPTIONAL_INT_ARRAY: "nullptr, 0, false",
    OPTIONAL_DTYPE: "-1",
    OPTIONAL_SCALAR: "0.0, 0, TR_SCALAR_ABSENT",
    OPTIONAL_DOUBLE: "0.0, false",
    OPTIONAL_GENERATOR: "nullptr",
    STRING: '"none", 4',
    OPTIONAL_STRING: "nullptr, 0, false",
    OPTIONAL_MEMORY_FORMAT: "-1",
}

_NULL_ARGUMENT = "null argument"



@dataclass(frozen=True)
class Fault:
    how: str
    bad: str
    reason: str = _NULL_ARGUMENT


_NULL_HANDLE = [Fault("is NULL", "nullptr")]
_NULL_ENTRY = Fault("holds a NULL", "null_entry.data(), 1",
                    "null tensor in {name}")
_UNKNOWN_KIND = Fault("has an unknown kind", "1.0, 1, 7",
                      "unknown scalar kind 7")


def _list_faults(data: str) -> list[Fault]:
    return [Fault("is NULL", "nullptr, 1"),
            Fault("has a negative length", f"{data}, -1")]


def _present_faults(data: str) -> list[Fault]:
    return [Fault("is present and NULL", "nullptr, 1, true"),
            Fault("is present with a negative length", f"{data}, -1, true")]


_FAULTS = {
    TENSOR: _NULL_HANDLE,
    MUTABLE_TENSOR: _NULL_HANDLE,
    INT_ARRAY: _list_faults("dims.data()"),
    TENSOR_LIST: [*_list_faults("tensors.data()"), _NULL_ENTRY],
    OPTIONAL_TENSOR_LIST: _list_faults("tensors.data()"),
    MUTABLE_TENSOR_LIST: [*_list_faults("tensors.data()"), _NULL_ENTRY],
    SCALAR: [Fault("is absent", "1.0, 1, TR_SCALAR_ABSENT",
                   "a required scalar is absent"),
             _UNKNOWN_KIND],
    OPTIONAL_SCALAR: [_UNKNOWN_KIND],
    SCALAR_LIST: [
        Fault("has no reals", "nullptr, integers.data(), kinds.data(), 1"),
        Fault("has no integers", "reals.data(), nullptr, kinds.data(), 1"),
        Fault("has no kinds", "reals.data(), integers.data(), nullptr, 1"),
        Fault("has a negative length",
              "reals.data(), integers.data(), kinds.data(), -1"),
    ],
    OPTIONAL_INT_ARRAY: _present_faults("dims.data()"),
    STRING: _list_faults('"none"'),
    OPTIONAL_STRING: _present_faults('"none"'),
}


@dataclass(frozen=True)
class Refusal:
    fault: str
    reason: str
    arguments: list[str]
    arguments_after_call: str = ""


def _outputs(op: Op) -> list[str]:
    if op.list_return is not None:
        return ["out[0], 1"]
    if op.list_result:
        return ["out.array()", "out.length()"]
    if op.returns > 1:
        return [f"out[{i}]" for i in range(op.returns)]
    return []


def _replaced(items: list[str], i: int, item: str) -> list[str]:
    return [*items[:i], item, *items[i + 1:]]


def _argument_refusal(op: Op, i: int, p: Param, fault: Fault) -> Refusal:
    outputs = _outputs(op)
    after_call = ", out" if outputs else ""
    if op.list_return is not None and i == 0 and fault.bad.endswith("-1"):
        # an out array as long as the bad list, so the length is the one fault
        outputs, after_call = ["out[0], -1"], ""
    return Refusal(
        fault=f"{p.name} {fault.how}",
        reason=fault.reason.format(name=p.name),
        arguments=[*_replaced([_VALID[q.kind] for q in op.params], i,
                              fault.bad),
                   *outputs],
        arguments_after_call=after_call,
    )


def _output_refusals(op: Op) -> list[Refusal]:
    valid = [_VALID[p.kind] for p in op.params]
    outputs = _outputs(op)
    if op.list_return is not None:
        return [
            Refusal("out is NULL", _NULL_ARGUMENT, [*valid, "nullptr, 1"]),
            Refusal(f"out is not as long as {op.list_return}", _NULL_ARGUMENT,
                    [*_replaced(valid, 0, "tensors.data(), 2"), *outputs],
                    ", out"),
        ]
    names = (["out", "out_len"] if op.list_result
             else [f"out{i}" for i in range(len(outputs))])
    return [
        Refusal(f"{name} is NULL", _NULL_ARGUMENT,
                [*valid, *_replaced(outputs, i, "nullptr")], f", out, {i}")
        for i, name in enumerate(names)
    ]


def refusals(op: Op) -> list[Refusal]:
    return [
        _argument_refusal(op, i, p, fault)
        for i, p in enumerate(op.params)
        for fault in _FAULTS.get(p.kind, [])
    ] + _output_refusals(op)


def _suite(shard: str) -> str:
    return f"GeneratedStatus{shard.title().replace('_', '')}"


def _test(shard: str, op: Op) -> list[str]:
    lines = [f"TEST_F({_suite(shard)}, {op.c_name}) {{"]
    if op.list_result:
        lines.append("  ArraySlot out;")
    elif _outputs(op):
        lines.append(f"  Slots<{op.returns}> out(tensor);")
    lines += [
        f'  refuses("{op.c_name}: {r.reason}", "{r.fault}", '
        f'{op.c_name}({", ".join(r.arguments)}){r.arguments_after_call});'
        for r in refusals(op)
    ]
    return [*lines, "}", ""]


def emit_status_test(shard: str, ops: list[Op]) -> str:
    lines = [BANNER, '#include "torchrkt/status_contract.hpp"', "",
             "namespace {", "",
             f"using {_suite(shard)} = StatusContract;", ""]
    for op in ops:
        if refusals(op):
            lines += _test(shard, op)
    return "\n".join([*lines, "}  // namespace"]) + "\n"


def emit_status_sources_cmake(shards: list[str]) -> str:
    return emit_target_sources(
        "torchrkt_tests",
        [f"tests/torchrkt/generated/{shard}_status_test.cpp"
         for shard in shards])


def report(ops: list[Op]) -> str:
    counts = {op.aten_name: len(refusals(op)) for op in ops}
    unguarded = sorted(name for name, count in counts.items() if not count)
    named = f": {', '.join(unguarded)}" if unguarded else ""
    return (f"codegen: status contract: {sum(counts.values())} refusal(s) "
            f"over {len(ops) - len(unguarded)} op(s); "
            f"{len(unguarded)} op(s) with no guarded slot{named}")
