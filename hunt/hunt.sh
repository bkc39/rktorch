#!/usr/bin/env bash
export OMP_NUM_THREADS=1
out=$PWD/hunt-out; mkdir -p "$out"
arm() {
  local label=$1 budget=$2 n=0 bad=0 s; shift 2
  local end=$((SECONDS + budget))
  while [ "$SECONDS" -lt "$end" ]; do
    n=$((n + 1))
    "$@" >"$out/$label.last" 2>&1; s=$?
    if [ "$s" != 0 ]; then bad=$((bad + 1)); cp "$out/$label.last" "$out/$label-$n-exit$s.log"; echo "ARM $label run $n exit=$s at $(date -u +%H:%M:%S)"; fi
  done
  echo "ARM $label: $bad bad of $n runs; $(tail -1 "$out/$label.last" | cut -c1-80)"
}
raco make hunt/cases.rkt hunt/main-only.rkt torch/tests/loader-workers-test.rkt
file='(require (submod (file "torch/tests/loader-workers-test.rkt") test))'
arm mps-2-workers 420 racket hunt/cases.rkt 40
arm cpu-2-workers 240 racket hunt/cases.rkt --cpu 40
arm mps-1-worker 240 racket hunt/cases.rkt --workers 1 40
arm mps-leaking 180 racket hunt/cases.rkt --only leaking 200
arm mps-main-only 180 racket hunt/main-only.rkt 40
arm file-a 1200 racket -e "$file" &
arm file-b 1200 racket -e "$file" &
wait
arm guard-cases 120 env DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib racket hunt/cases.rkt 3
arm guard-file 240 env DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib racket -e "$file"
