"""`nix run .#codegen -- census [--manifest PATH]`: the generator's report on
the vendored schema, without generating. --manifest writes the parity manifest
of the bound ops."""

from __future__ import annotations

import argparse
from pathlib import Path

from .emit_manifest import emit_manifest
from .generate import bound_ops, read_schema, report


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="codegen census")
    parser.add_argument("--manifest", type=Path, metavar="PATH")
    options = parser.parse_args(argv)

    ops, skips = bound_ops(read_schema())
    print(report(ops, skips))
    if options.manifest is not None:
        options.manifest.write_text(emit_manifest(ops))
