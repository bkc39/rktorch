"""Emit the parity manifest that drives torch/tests/generated-parity-test.rkt."""

from __future__ import annotations

from .emit_racket import BANNER
from .ir import (
    DOUBLE,
    INT_ARRAY,
    OPTIONAL_DOUBLE,
    OPTIONAL_INT_ARRAY,
    OPTIONAL_SCALAR,
    SCALAR,
    Op,
    Param,
)

HEADER = [
    ";; Parity manifest, one entry per op:",
    ";; (racket-name aten-name (argument ...) inplace? returns), where an",
    ";; argument is (schema-name kind [#:length n] [#:default v] [#:kw]).",
    ";; #:length is the 2 of int[2]; a schema default of None reads #f.",
    ";; returns counts the Tensor returns; list is one Tensor per element of",
    ";; the first argument, 0 an op that only updates its arguments.",
    ";; Consumed by torch/tests/private/parity-manifest.rkt.",
]

_FLOAT_KINDS = frozenset({SCALAR, DOUBLE, OPTIONAL_SCALAR, OPTIONAL_DOUBLE})
_ARRAY_KINDS = frozenset({INT_ARRAY, OPTIONAL_INT_ARRAY})
_NAMED = {"None": "#f", "True": "#t", "False": "#f", "Mean": "1"}


def _float(text: str) -> str:
    value = float(text)
    if value in (float("inf"), float("-inf")):
        return "+inf.0" if value > 0 else "-inf.0"
    return repr(value)


def _default(p: Param) -> str:
    text = p.default
    if text in _NAMED:
        return _NAMED[text]
    if p.kind in _FLOAT_KINDS:
        return _float(text)
    if p.kind in _ARRAY_KINDS:
        if text.startswith("["):
            return f"({' '.join(text[1:-1].replace(',', ' ').split())})"
        if p.length is None:
            raise ValueError(f"{p.name}: {text!r} fills a list of no length")
        return f"({' '.join([text] * p.length)})"
    return str(int(text))


def _argument(p: Param) -> str:
    pieces = [p.name, p.kind]
    if p.length is not None:
        pieces += ["#:length", str(p.length)]
    if p.default is not None:
        pieces += ["#:default", _default(p)]
    if p.kw_only:
        pieces.append("#:kw")
    return f"({' '.join(pieces)})"


def _entry(op: Op) -> str:
    arguments = "\n   ".join(_argument(p) for p in op.params)
    inplace = "#t" if op.inplace else "#f"
    returns = "list" if op.list_return is not None else op.returns
    return (f' ({op.racket_name} "{op.python_name}"\n'
            f"  ({arguments})\n  {inplace} {returns})")


def emit_manifest(ops: list[Op]) -> str:
    entries = [_entry(op) for op in sorted(ops, key=lambda o: o.racket_name)]
    return "\n".join([BANNER.rstrip(), *HEADER, "(", *entries, ")"]) + "\n"
