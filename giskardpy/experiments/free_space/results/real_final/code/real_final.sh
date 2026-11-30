#!/bin/bash
# Usage: real_final.sh <output folder>
# Tests the weight chosen by real_tuning.sh on unused scenes. Only real_0.03 is judged.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
out=$1; mkdir -p "$out"
compare() { # name, settings...
  name=$1; shift
  env "$@" ./tune.sh "$out/free_$name.jsonl" 1200 25 whole_body > "$out/free_$name.log" 2>&1
  env "$@" ./tune.sh "$out/hold_$name.jsonl" 1300 15 whole_body hold > "$out/hold_$name.log" 2>&1
  echo "$name done"
}
compare real_0.03 REAL_AVOIDANCE=1 REAL_DAMPING=0.03
compare mesh SPHERES=0 ARM_DAMPING=0
compare old_damping REAL_AVOIDANCE=1 REAL_DAMPING=0
