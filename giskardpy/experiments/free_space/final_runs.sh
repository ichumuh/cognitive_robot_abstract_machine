#!/bin/bash
# Usage: final_runs.sh <output folder> <first scene, gripper free> <count> <first scene, gripper forward> <count>
# Compares the chosen version with the ones before it on the same scenes.
# Do not change the code while this runs, every scene type starts a new process.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
out=$1; mkdir -p "$out"
before="SPHERES=0 ARM_DAMPING=0 STAND_ROOM=0 STAND_UNLOCK=never"
compare() { # name, method, settings...
  name=$1 method=$2; shift 2
  env "$@" ./tune.sh "$out/free_$name.jsonl" "$free_first" "$free_count" "$method" > "$out/free_$name.log" 2>&1
  env "$@" ./tune.sh "$out/hold_$name.jsonl" "$hold_first" "$hold_count" "$method" hold > "$out/hold_$name.log" 2>&1
  echo "$name done"
}
free_first=$2 free_count=$3 hold_first=$4 hold_count=$5
compare stand_new stand X=1
compare stand_before stand $before
compare whole_body_before whole_body $before
compare whole_body_new_avoidance whole_body X=1
compare stand_trace_new stand_trace X=1
