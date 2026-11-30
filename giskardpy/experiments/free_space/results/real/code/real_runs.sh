#!/bin/bash
# Usage: real_runs.sh <output folder>
# Compares the spheres and JointDamping of Giskard with its meshes and with the prototype, on new scenes.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
out=$1; mkdir -p "$out"
compare() { # name, settings...
  name=$1; shift
  env "$@" ./tune.sh "$out/free_$name.jsonl" 1000 25 whole_body > "$out/free_$name.log" 2>&1
  env "$@" ./tune.sh "$out/hold_$name.jsonl" 1100 15 whole_body hold > "$out/hold_$name.log" 2>&1
  echo "$name done"
}
compare real REAL_AVOIDANCE=1
compare mesh SPHERES=0 ARM_DAMPING=0
compare prototype X=1
