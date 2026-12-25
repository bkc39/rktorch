"""Orchestrate generation: parse schema, choose the bound ops, emit all
layers, report. Run as `nix run .#codegen`, which supplies the
torchgen that reads the vendored schema; output paths resolve relative to
this file, so cwd only matters for the module lookup."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NoReturn

from torchgen.gen import parse_native_yaml
from torchgen.model import NativeFunction

from . import emit_cpp, emit_racket, emit_status_tests
from .emit_manifest import emit_manifest
from .ir import Op, Skip, classify, targeted

ROOT = Path(__file__).resolve().parents[1]
ATEN = ROOT / "codegen" / "aten"
DENYLIST = ROOT / "codegen" / "denylist.txt"
PRIVATE_OPS = ROOT / "codegen" / "private-ops.txt"
LIBRARY = ROOT / "torch"

CPP_INCLUDE = ROOT / "cpp" / "include" / "torchrkt" / "c_api" / "generated"
CPP_UMBRELLA = ROOT / "cpp" / "include" / "torchrkt" / "c_api" / "generated.h"
CPP_SRC = ROOT / "cpp" / "src" / "torchrkt" / "generated"
CPP_STATUS_TESTS = ROOT / "cpp" / "tests" / "torchrkt" / "generated"
RKT_WRAPPERS = ROOT / "torch" / "generated.rkt"
RKT_SHARDS = ROOT / "torch" / "generated"
MANIFEST = ROOT / "torch" / "tests" / "generated-parity.rktd"
ABI_STAMP = ROOT / "torch" / "foreign" / "raw" / "abi-stamp.rktd"
ABI_STAMP_SCRIPT = ROOT / "cpp" / "cmake" / "abi_stamp.cmake"


def read_schema() -> dict[str, NativeFunction]:
    parsed = parse_native_yaml(
        str(ATEN / "native_functions.yaml"), str(ATEN / "tags.yaml")
    )
    return {str(f.func.name): f for f in parsed.native_functions}


def _refuse_line(path: Path, number: int, why: str) -> NoReturn:
    sys.exit(f"codegen/{path.name}:{number}: {why}")


def _refuse_op(path: Path, name: str, why: str) -> NoReturn:
    number = next(
        number
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if line.split()[:1] == [name])
    _refuse_line(path, number, f"{name}: {why}")


def _read_ops(path: Path) -> dict[str, str]:
    reasons: dict[str, str] = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = re.fullmatch(r"(\w+(?:\.\w+)?)(?:\s+(.*\S))?\s*", line)
        if fields is None:
            _refuse_line(path, number, "malformed line (want "
                         f"'<aten-op-name> <reason>'): {line!r}")
        name, reason = fields.groups()
        if reason is None:
            _refuse_line(path, number, f"{name}: gives no reason")
        if name in reasons:
            _refuse_line(path, number, f"{name}: listed twice")
        if reasons and name < next(reversed(reasons)):
            _refuse_line(path, number, f"{name}: out of order")
        reasons[name] = reason
    return reasons


def read_denylist() -> dict[str, str]:
    return _read_ops(DENYLIST)


def read_private_ops() -> dict[str, str]:
    return _read_ops(PRIVATE_OPS)


def _wanted(schema: dict[str, NativeFunction]) -> list[NativeFunction]:
    denied, private = read_denylist(), read_private_ops()
    for path, names in ((DENYLIST, denied), (PRIVATE_OPS, private)):
        for name in names:
            if name not in schema:
                _refuse_op(path, name, "not in native_functions.yaml")
    for name in denied:
        verdict = classify(schema[name])
        if not targeted(schema[name]) and name not in private:
            _refuse_op(DENYLIST, name, "outside the target and not requested, "
                       "so the line does nothing")
        if isinstance(verdict, Skip):
            _refuse_op(DENYLIST, name,
                       f"the generator skips it anyway: {verdict.reason}")
    for name in private:
        verdict = classify(schema[name])
        if targeted(schema[name]):
            _refuse_op(PRIVATE_OPS, name, "public, so bound without a request")
        if name in denied:
            _refuse_op(PRIVATE_OPS, name, "also denied")
        if isinstance(verdict, Skip):
            _refuse_op(PRIVATE_OPS, name,
                       f"the generator can't bind it: {verdict.reason}")
        if "backward" in name:
            _refuse_op(PRIVATE_OPS, name, "a backward op")
    return [f for name, f in schema.items()
            if name in private or (targeted(f) and name not in denied)]


def _refuse_clashes(ops: list[Op]) -> None:
    for kind in ("c_name", "racket_name"):
        seen: dict[str, str] = {}
        for op in ops:
            name = getattr(op, kind)
            if name in seen:
                sys.exit(f"codegen: {kind} collision: {op.aten_name!r} and "
                         f"{seen[name]!r} both map to {name}")
            seen[name] = op.aten_name


def _refuse_argument_clashes(ops: list[Op]) -> None:
    for op in ops:
        names = {p.name for p in op.params}
        for p in op.params:
            for suffix in ("len", "has", "int", "kind"):
                if f"{p.name}_{suffix}" in names:
                    sys.exit(f"codegen: {op.aten_name}: the argument "
                             f"{p.name}_{suffix} is also a C argument of "
                             f"{p.name}")


def _refuse_lost_symbols(ops: list[Op]) -> None:
    emitted = {op.c_name for op in ops}
    for path in sorted(LIBRARY.rglob("*.rkt")):
        if LIBRARY / "generated" in path.parents:
            continue
        for symbol in re.findall(r"\btr_gen_\w+", path.read_text()):
            if symbol not in emitted:
                sys.exit(f"{path.relative_to(LIBRARY.parent)}: names {symbol}, "
                         "which no bound op emits")


def bound_ops(schema: dict[str, NativeFunction]) -> tuple[list[Op], list[Skip]]:
    verdicts = [classify(f) for f in _wanted(schema)]
    ops = sorted((v for v in verdicts if isinstance(v, Op)),
                 key=lambda op: op.c_name)
    _refuse_clashes(ops)
    _refuse_argument_clashes(ops)
    _refuse_lost_symbols(ops)
    return ops, [v for v in verdicts if isinstance(v, Skip)]


def report(ops: list[Op], skips: list[Skip]) -> str:
    causes = Counter(skip.cause for skip in skips).most_common()
    return "\n".join([
        f"bound    {len(ops):5}  {len(read_private_ops())} private",
        f"denied   {len(read_denylist()):5}",
        f"skipped  {len(skips):5}",
        *(f"  {count:5}  {cause}" for cause, count in causes),
    ])


def _clean(directory: Path, suffixes: tuple[str, ...]) -> None:
    if not directory.is_dir():
        return
    for child in directory.iterdir():
        if child.is_file() and child.suffix in suffixes:
            child.unlink()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _clang_format(paths: list[Path]) -> None:
    exe = shutil.which("clang-format")
    if exe is None:
        print("codegen: clang-format not on PATH; skipping format pass",
              file=sys.stderr)
        return
    subprocess.run([exe, "-i", *(str(p) for p in paths)], check=True)


def _abi_stamp() -> None:
    exe = shutil.which("cmake")
    if exe is None:
        sys.exit(f"codegen: cmake not on PATH; {ABI_STAMP.relative_to(ROOT)} "
                 "would go stale (it hashes the headers just written)")
    subprocess.run([exe, f"-DOUT={ABI_STAMP}", "-P", str(ABI_STAMP_SCRIPT)],
                   check=True)


def main() -> None:
    all_ops, skips = bound_ops(read_schema())
    shards: dict[str, list[Op]] = {}
    for op in all_ops:
        shards.setdefault(op.shard, []).append(op)
    shard_names = sorted(shards)

    _clean(CPP_INCLUDE, (".h",))
    _clean(CPP_SRC, (".cpp", ".cmake"))
    _clean(CPP_STATUS_TESTS, (".cpp", ".cmake"))

    cpp_paths = []
    for shard in shard_names:
        header = CPP_INCLUDE / f"{shard}.h"
        source = CPP_SRC / f"{shard}.cpp"
        _write(header, emit_cpp.emit_header(shard, shards[shard]))
        _write(source, emit_cpp.emit_source(shard, shards[shard]))
        status_test = CPP_STATUS_TESTS / f"{shard}_status_test.cpp"
        _write(status_test,
               emit_status_tests.emit_status_test(shard, shards[shard]))
        cpp_paths += [header, source, status_test]
    _write(CPP_UMBRELLA, emit_cpp.emit_umbrella(shard_names))
    cpp_paths.append(CPP_UMBRELLA)
    _write(CPP_SRC / "sources.cmake", emit_cpp.emit_sources_cmake(shard_names))
    _write(CPP_STATUS_TESTS / "sources.cmake",
           emit_status_tests.emit_status_sources_cmake(shard_names))
    _clean(RKT_SHARDS, (".rkt",))
    for shard in shard_names:
        _write(RKT_WRAPPERS.parent / emit_racket.shard_module(shard),
               emit_racket.emit_shard(shards[shard]))
    _write(RKT_WRAPPERS, emit_racket.emit_wrappers(shards))
    _write(MANIFEST, emit_manifest(all_ops))
    _clang_format(cpp_paths)
    _abi_stamp()

    print("codegen: shards: " + ", ".join(
        f"{shard} {len(shards[shard])}" for shard in shard_names))
    print(emit_status_tests.report(all_ops))
    print(report(all_ops, skips))
