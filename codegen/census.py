"""`nix run .#codegen -- census [--manifest PATH]`: how much of the vendored
schema the generator admits, and which argument or return shapes block the
rest. --manifest writes the parity manifest of every admitted op."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from torchgen.model import NativeFunction

from .emit_manifest import emit_manifest
from .generate import read_allowlist, read_schema
from .ir import Op, Skip, classify


def _targeted(f: NativeFunction) -> bool:
    name = str(f.func.name)
    return not (f.func.arguments.out or name.startswith("_")
                or "backward" in name)


def _cause(skip: Skip) -> str:
    unsupported = re.match(r"unsupported arg type: [^:]+: (.*)", skip.reason)
    if unsupported:
        return f"argument of type {unsupported[1]}"
    return skip.reason.split(" (")[0].split(":")[0]


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="codegen census")
    parser.add_argument("--manifest", type=Path, metavar="PATH")
    options = parser.parse_args(argv)

    schema = read_schema()
    bound = {name for _, name, _ in read_allowlist()}
    targets = [name for name, f in schema.items() if _targeted(f)]
    verdicts = {name: classify(schema[name], "census")
                for name in {*targets, *bound}}
    free = [name for name in targets
            if name not in bound and isinstance(verdicts[name], Op)]
    blocked = Counter(_cause(verdicts[name]) for name in targets
                      if name not in bound
                      and isinstance(verdicts[name], Skip))
    in_target = bound.intersection(targets)

    print(f"target   {len(targets):5}  public, not out=, not backward")
    print(f"bound    {len(in_target):5}  and {len(bound - in_target)} "
          "outside the target")
    print(f"free     {len(free):5}  the generator admits them today")
    print(f"blocked  {blocked.total():5}")
    for cause, count in blocked.most_common():
        print(f"  {count:5}  {cause}")

    if options.manifest is not None:
        admitted = [verdicts[name] for name in [*bound, *free]
                    if isinstance(verdicts[name], Op)]
        options.manifest.write_text(emit_manifest(admitted))
        print(f"wrote {len(admitted)} admitted op(s) to {options.manifest}")
