#!/usr/bin/env bash
#
#   scripts/platform/linux/build.sh <work-dir> [cpu|cuda]
#
# cuda needs Nix, which fetches every input, and compiles with no network.
set -euo pipefail

usage="usage: build.sh <work-dir> [cpu|cuda]"
work=$(realpath -m "${1:?$usage}")
variant=${2:-cpu}
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
image=quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae
mkdir -p "$work"

inputs=()
case $variant in
  cpu) ;;
  cuda)
    # The link in the work directory keeps the mounted paths from a
    # garbage collection.
    nix build --out-link "$work/inputs" .#cuda-build-inputs
    sources=$work/inputs
    libtorch=$(realpath "$sources/libtorch")
    toolkit=$(realpath "$sources/toolkit")
    mkdir -p "$work/dl"
    cp -Lf --no-preserve=mode "$sources"/sources/* "$work/dl/"
    inputs=(--network none -v "$libtorch:/inputs/libtorch:ro" -v "$toolkit:/inputs/cuda:ro"
            -e "LIBTORCH_PIN=$(basename "$libtorch") $(basename "$toolkit")")
    ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

docker run --rm --name "torchrkt-manylinux-$$" \
  --cpus 4 --memory 16g \
  -u "$(id -u):$(id -g)" -e HOME=/work -e JOBS=4 -e IMAGE="$image" -e VARIANT="$variant" \
  "${inputs[@]}" -v "$PWD:/src:ro" -v "$work:/work" \
  "$image" bash /src/scripts/platform/linux/in-container.sh
