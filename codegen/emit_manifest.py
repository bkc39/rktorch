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

_SCALAR_KINDS = frozenset({SCALAR, OPTIONAL_SCALAR})
_FLOAT_KINDS = frozenset({DOUBLE, OPTIONAL_DOUBLE})
_ARRAY_KINDS = frozenset({INT_ARRAY, OPTIONAL_INT_ARRAY})
_NAMED = {"None": "#f", "True": "#t", "False": "#f", "Mean": "1"}


def _float(text: str) -> str:
    value = float(text)
    if value in (float("inf"), float("-inf")):
        return "+inf.0" if value > 0 else "-inf.0"
    return repr(value)


def _scalar(text: str) -> str:
    try:
        return str(int(text))
    except ValueError:
        return _float(text)


def _default(p: Param) -> str:
    text = p.schema_default
    if text in _NAMED:
        return _NAMED[text]
    if p.kind in _SCALAR_KINDS:
        return _scalar(text)
    if p.kind in _FLOAT_KINDS:
        return _float(text)
    if p.kind in _ARRAY_KINDS:
        if text.startswith("["):
            return f"({' '.join(text[1:-1].replace(',', ' ').split())})"
        if p.fixed_length is None:
            raise ValueError(f"{p.name}: {text!r} fills a list of no length")
        return f"({' '.join([text] * p.fixed_length)})"
    return str(int(text))


def _argument(p: Param) -> str:
    pieces = [p.name, p.kind]
    if p.fixed_length is not None:
        pieces += ["#:length", str(p.fixed_length)]
    if p.schema_default is not None:
        pieces += ["#:default", _default(p)]
    if p.kw_only:
        pieces.append("#:kw")
    return f"({' '.join(pieces)})"


def _entry(op: Op) -> str:
    arguments = "\n   ".join(_argument(p) for p in op.params)
    inplace = "#t" if op.inplace else "#f"
    retry = " #:no-retry" if op.no_retry else ""
    returns = "list" if op.list_return is not None else op.returns
    return (f' ({op.racket_name} "{op.python_name}"\n'
            f"  ({arguments})\n  {inplace} {returns}{retry})")


def emit_manifest(ops: list[Op]) -> str:
    entries = [_entry(op) for op in sorted(ops, key=lambda o: o.racket_name)]
    return "\n".join([BANNER.rstrip(), "(", *entries, ")"]) + "\n"
