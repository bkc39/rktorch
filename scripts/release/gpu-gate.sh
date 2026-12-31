#!/usr/bin/env bash
#
#   scripts/release/gpu-gate.sh <assets-dir> [<work-dir>]
#
# Installs a release's CUDA package in a clean container and trains on this
# host's GPU; docs/releasing.md says when to run it. The report is
# <work-dir>/gpu-gate.md.
set -euo pipefail

usage="usage: gpu-gate.sh <assets-dir> [<work-dir>]"
root=$(cd "$(dirname "$0")/../.." && pwd)
assets=$(realpath "${1:?$usage}")
work=$(realpath -m "${2:-$root/.scratch/gpu-gate}")
run=$work/run
image=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
installer=racket-9.1-x86_64-linux-buster-cs.sh
cpu_package=torch-x86_64-linux
cuda_package=torch-cuda-x86_64-linux
refuse() { echo "gpu-gate: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

[ -f "$assets/manifest.json" ] || refuse "there is no manifest.json in $assets"
read -r tag commit < <(racket -l racket/base -l json -e '
  (define manifest (read-json))
  (printf "~a ~a\n" (hash-ref manifest (quote tag)) (hash-ref manifest (quote commit)))' \
  <"$assets/manifest.json")
head=$(git -C "$root" rev-parse HEAD)
[ "$head" = "$commit" ] ||
  refuse "the manifest.json is of commit $commit, but the checkout, whose torch is installed, is at $head"

rm -rf "$run"
mkdir -p "$run/zips" "$run/home" "$work/dl"

package_from() {
  if [ -f "$assets/$1.zip" ]; then
    racket "$root/scripts/release/release.rkt" check-carried "$assets" "$1" "$assets/$1.zip" &&
      cp "$assets/$1.zip" "$assets/$1.zip.CHECKSUM" "$run/zips/" &&
      echo "the assets"
  else
    "$root/scripts/release/fetch-carried.sh" "$assets" bkc39/rktorch "$1" "$run/zips"
  fi
}
step "the packages of $tag"
cpu_from=$(package_from $cpu_package)
cuda_from=$(package_from $cuda_package)
printf '%s from %s\n' $cpu_package "$cpu_from" $cuda_package "$cuda_from"

read -r record tolerance < <(awk -F' *[|] *' '$2 == "04-mlp" { print $7, $8 }' "$root/docs/epoch-check.md") ||
  refuse "docs/epoch-check.md has no 04-mlp row"

nvidia_smi=$(command -v nvidia-smi) || refuse "there is no nvidia-smi on this host"
gpu_args=(-v "$nvidia_smi:/usr/bin/nvidia-smi:ro")
for device in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm; do
  [ -e "$device" ] || refuse "there is no $device on this host"
  gpu_args+=(--device "$device")
done
[ ! -e /dev/nvidia-uvm-tools ] || gpu_args+=(--device /dev/nvidia-uvm-tools)
while read -r soname path; do
  gpu_args+=(-v "$(realpath "$path"):/usr/lib/x86_64-linux-gnu/$soname:ro")
done < <(/sbin/ldconfig -p | awk '/x86-64/ && !seen[$1]++ &&
  $1 ~ /^(libcuda\.so\.1|libnvidia-(ml|ptxjitcompiler)\.so\.1|libnvidia-nvvm[0-9]*\.so\.4|libnvidia-gpucomp\.so\..+)$/ {
    print $1, $NF }')

gpu=torchrkt-gate-gpu-$$
no_gpu=torchrkt-gate-no-gpu-$$
trap 'docker rm -f $gpu $no_gpu >/dev/null 2>&1 || true' EXIT
container() {
  local name=$1
  shift
  docker run -d --init --name "$name" --cpus 4 --memory 12g -u "$(id -u):$(id -g)" -w /work \
    -e HOME=/work/home -e PLTUSERHOME=/work/home \
    -e PATH=/work/racket/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -v "$run:/work" -v "$work/dl:/dl:ro" -v "$root/scripts/platform:/scripts:ro" \
    "$@" "$image" sleep infinity >/dev/null
}

step "a container with the GPU"
container "$gpu" "${gpu_args[@]}"
card=$(docker exec "$gpu" nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) ||
  refuse "nvidia-smi failed in the container: $card"
echo "$card"

step "the catalog"
"$root/scripts/platform/catalog.sh" "$run/zips/$cpu_package.zip" "$run/catalog" /work/catalog "" \
  "$run/zips/$cuda_package.zip" ""
"$root/scripts/platform/fetch.sh" "$work/dl" "$installer"
cp "$root/scripts/gpu-checks.rkt" "$run/"

step "install Racket"
docker exec -u 0 "$gpu" sh -c \
  '(apt-get update && apt-get install -y ca-certificates libsqlite3-0) >/dev/null 2>&1' ||
  refuse "apt-get failed in the container"
docker exec "$gpu" sh "/dl/$installer" --in-place --dest /work/racket >"$run/racket.log" 2>&1 ||
  { tail -20 "$run/racket.log"; refuse "Racket's installer failed"; }

table=$run/table
record() { printf '| %s | %s | %s | %s |\n' "$@" | tee -a "$table"; }
verdict() { if "$@"; then echo PASS; else echo FAIL; fi; }
matches() { [[ $1 =~ $2 ]]; }

checks() {
  local container=$1 device=$2 where=$3 stderr=$4 status=0 err
  docker exec "$container" racket gpu-checks.rkt "$device" "$record" "$tolerance" \
    >"$run/$device.rows" 2>"$run/$device.err" || status=$?
  sed "s/^/| $where /" "$run/$device.rows" | tee -a "$table"
  record "$where" "the checks ran to the end" "exit status $status" "$(verdict [ $status = 0 ])"
  err=$(<"$run/$device.err")
  record "$where" "stderr" "$(printf %s "${err:-empty}" | tr '\n|' ' /')" "$(verdict matches "$err" "$stderr")"
}

step "install $tag and run the smoke"
if docker exec -e SMOKE_HOME=/work/home -e SMOKE_PACKAGES="torch $cuda_package" "$gpu" \
  bash /scripts/smoke-install.sh /work/catalog "ubuntu:24.04 with the GPU" 2>&1 | tee "$run/install.log"; then
  record "GPU" "install and smoke" \
    "$(grep -E '^wall |^[0-9]+ tests? passed' "$run/install.log" | paste -sd,)" PASS
  step "with the GPU"
  checks "$gpu" cuda "GPU" '^$'
  step "without the GPU"
  container "$no_gpu" --network none
  checks "$no_gpu" cpu "no GPU" \
    $'^rktorch-native: torch-cuda-x86_64-linux is installed, but torch uses the CPU library: [^\n]+$'
else
  record "GPU" "install and smoke" "$(tail -1 "$run/install.log")" FAIL
fi

outcome=PASS
if grep -q '| FAIL |$' "$table"; then outcome=FAIL; fi
{
  cat <<REPORT
# The GPU gate of $tag: $outcome

- commit: $(git -C "$root" describe --always --abbrev=40 --exclude '*' --dirty=", with local changes")
- date: $(date -u +'%Y-%m-%d %H:%M UTC')
- GPU, driver: $card
- image: $image
- Racket: $(docker exec "$gpu" racket -e '(display (version))')
- $cpu_package: from $cpu_from, $(sha256sum <"$run/zips/$cpu_package.zip" | cut -c1-64)
- $cuda_package: from $cuda_from, $(sha256sum <"$run/zips/$cuda_package.zip" | cut -c1-64)

| container | check | value | verdict |
|---|---|---|---|
REPORT
  cat "$table"
} >"$work/gpu-gate.md"
step "$work/gpu-gate.md"
cat "$work/gpu-gate.md"
[ "$outcome" = PASS ]
