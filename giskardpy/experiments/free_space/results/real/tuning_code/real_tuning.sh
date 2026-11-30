#!/bin/bash
# Usage: real_tuning.sh <output folder>
# Looks for what makes the real version slower, on the scenes it was first tested on.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
out=$1; mkdir -p "$out"
compare() { # name, settings...
  name=$1; shift
  env "$@" ./tune.sh "$out/free_$name.jsonl" 1000 25 whole_body > "$out/free_$name.log" 2>&1
  env "$@" ./tune.sh "$out/hold_$name.jsonl" 1100 15 whole_body hold > "$out/hold_$name.log" 2>&1
  echo "$name done"
}
compare old_damping REAL_AVOIDANCE=1 REAL_DAMPING=0
compare real_0.03 REAL_AVOIDANCE=1 REAL_DAMPING=0.03
compare real_0.01 REAL_AVOIDANCE=1 REAL_DAMPING=0.01
