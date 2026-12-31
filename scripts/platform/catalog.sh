#!/usr/bin/env bash
#
#   scripts/platform/catalog.sh <platform-zip> <out-dir> [<url-root> [<https-root> [<platform-zip> <https-root>]...]]
#
# A platform zip with a non-empty https root is cataloged at that root.
set -euo pipefail

usage="usage: catalog.sh <platform-zip> <out-dir> [<url-root> [<https-root> [<platform-zip> <https-root>]...]]"
platforms=("$(realpath "${1:?$usage}")")
mkdir -p "${2:?$usage}"
out=$(realpath "$2")
local_root=file://${3:-/catalog}/zips
roots=("${4:-$local_root}")
shift $(($# < 4 ? $# : 4))
while [ "$#" -gt 0 ]; do
  [ "$#" -ge 2 ] || { echo "$usage" >&2; exit 2; }
  platforms+=("$(realpath "$1")")
  roots+=("${2:-$local_root}")
  shift 2
done
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

rm -rf "$out"
mkdir -p "$out/src" "$out/zips" "$out/catalog/pkg"

entry() {
  local name
  name=$(basename "$1" .zip)
  racket scripts/platform/catalog-entry.rkt "$name" "$2/$name.zip" "$1" >"$out/catalog/pkg/$name"
}

git archive --prefix=torch/ HEAD:torch | tar -x -C "$out/src"
raco pkg create --format zip --dest "$out/zips" "$out/src/torch" >/dev/null
entry "$out/zips/torch.zip" "$local_root"
for i in "${!platforms[@]}"; do
  cp "${platforms[$i]}" "${platforms[$i]}.CHECKSUM" "$out/zips/"
  entry "${platforms[$i]}" "${roots[$i]}"
done
ls -l "$out/zips"
