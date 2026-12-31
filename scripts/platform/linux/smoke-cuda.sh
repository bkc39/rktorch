#!/usr/bin/env bash
#
#   [SMOKE_HOME=<dir>] scripts/platform/linux/smoke-cuda.sh <catalog-dir> <host-label> [--no-download]
#
# For a host without a usable NVIDIA driver. --no-download keeps the package's
# hook from downloading NVIDIA's libraries.
set -euo pipefail

usage="usage: smoke-cuda.sh <catalog-dir> <host-label> [--no-download]"
catalog=${1:?$usage}
host=${2:?$usage}
case ${3:-} in
  "") download=true ;;
  --no-download) download=false; export PLT_PKG_BUILD_SERVICE=1 ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
SMOKE_HOME=${SMOKE_HOME:-$(mktemp -d)}
export SMOKE_HOME
tmp=$(mktemp -d)
step() { printf '\n== %s\n' "$*"; }

# The smoke allows no stderr, and torch logs that it uses the CPU library.
SMOKE_PACKAGES="torch torch-cuda-x86_64-linux" PLTSTDERR="error none@rktorch-native" \
  "$(dirname "$0")/../smoke-install.sh" "$catalog" "$host"

unset PLTADDONDIR PLTSTDERR TORCHRKT_NATIVE_LIB_PATH
export PLTUSERHOME=$SMOKE_HOME

if [ "$download" = true ]; then
  step "NVIDIA's libraries"
  racket -l racket/base -l torch/foreign/raw/cuda-package -e '
    (define files (preload-files (installed-manifest)))
    (for ([file (in-list files)]) (printf "~a ~a\n" (file-size file) file))
    (printf "~a files\n" (length files))'

  step "racket -l torch/fetch-cuda downloads nothing more"
  racket -l torch/fetch-cuda | tee "$tmp/fetch"
  if [ "$(wc -l <"$tmp/fetch")" != 1 ] || grep -q downloading "$tmp/fetch"; then
    echo "smoke-cuda: torch/fetch-cuda found libraries missing after the install" >&2
    exit 1
  fi
fi

step "torch says once that it uses the CPU library"
if ! racket -l racket/base -l torch -e '(when (cuda-available?) (error "cuda-available? is #t"))' 2>"$tmp/stderr"; then
  cat "$tmp/stderr" >&2
  echo "smoke-cuda: torch failed on a host without a GPU" >&2
  exit 1
fi
cat "$tmp/stderr"
if [ "$(wc -l <"$tmp/stderr")" != 1 ] ||
  ! grep -q '^rktorch-native: torch-cuda-x86_64-linux is installed, but torch uses the CPU library: ' "$tmp/stderr"; then
  echo "smoke-cuda: expected one line on stderr, the loader's" >&2
  exit 1
fi

step "CUDA SMOKE OK: $host"
