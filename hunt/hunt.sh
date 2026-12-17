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
arm mps-leaking 420 racket hunt/cases.rkt --only leaking 200
arm file-a 4800 racket -e "$file" &
arm file-b 4800 racket -e "$file" &
wait
