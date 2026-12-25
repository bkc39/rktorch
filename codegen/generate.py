"""Orchestrate generation: parse schema, filter by allowlist, classify,
emit all layers, report. Run as `nix run .#codegen`, which supplies the
torchgen that reads the vendored schema; output paths resolve relative to
this file, so cwd only matters for the module lookup."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from torchgen.gen import parse_native_yaml
from torchgen.model import NativeFunction

from . import emit_cpp, emit_racket, emit_status_tests
from .emit_manifest import emit_manifest
from .ir import Op, Skip, classify

ROOT = Path(__file__).resolve().parents[1]
ATEN = ROOT / "codegen" / "aten"
ALLOWLIST = ROOT / "codegen" / "allowlist.txt"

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


def read_allowlist() -> list[str]:
    names: list[str] = []
    for raw_line in ALLOWLIST.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if len(line.split()) != 1:
            sys.exit(f"allowlist: malformed line (want '<op>'): {raw_line!r}")
        if line in names:
            sys.exit(f"allowlist: duplicate entry: {line}")
        names.append(line)
    return names


def _refuse_clashes(ops: list[Op]) -> None:
    for kind in ("c_name", "racket_name"):
        seen: dict[str, str] = {}
        for op in ops:
            name = getattr(op, kind)
            if name in seen:
                sys.exit(f"codegen: {kind} collision: {op.aten_name!r} and "
                         f"{seen[name]!r} both map to {name}")
            seen[name] = op.aten_name


def bound_ops(schema: dict[str, NativeFunction]) -> tuple[list[Op], list[Skip]]:
    ops: list[Op] = []
    skips: list[Skip] = []
    for name in read_allowlist():
        if name not in schema:
            sys.exit(f"allowlist: {name!r} not found in native_functions.yaml")
        verdict = classify(schema[name])
        (skips if isinstance(verdict, Skip) else ops).append(verdict)
    _refuse_clashes(ops)
    return sorted(ops, key=lambda op: op.c_name), skips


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

    print(f"codegen: generated {len(all_ops)} op(s) across "
          f"{len(shard_names)} shard(s): {', '.join(shard_names)}")
    print(emit_status_tests.report(all_ops))
    for skip in skips:
        print(f"codegen: SKIPPED {skip.aten_name}: {skip.reason}")
