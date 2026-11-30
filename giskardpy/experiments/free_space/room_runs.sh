#!/bin/bash
# Usage: room_runs.sh <output folder>
# Compares how much room counts, and the gripper facing forward, on tuning scenes.
# Do not change the code while this runs, every scene type starts a new process.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
out=$1; mkdir -p "$out"
export SPHERES=1 ARM_DAMPING=0.1
gripper_free() { name=$1; shift; env "$@" ./tune.sh "$out/free_$name.jsonl" 10 15 stand > "$out/free_$name.log" 2>&1; echo "free $name done"; }
gripper_forward() { name=$1; shift; env "$@" ./tune.sh "$out/hold_$name.jsonl" 0 15 stand hold > "$out/hold_$name.log" 2>&1; echo "hold $name done"; }
gripper_free cost40 STAND_UNLOCK=stuck STAND_ROOM_COST=40
gripper_free wanted12 STAND_UNLOCK=stuck STAND_ROOM_WANTED=0.12
gripper_forward old STAND_ROOM=0
gripper_forward stuck STAND_UNLOCK=stuck
gripper_forward cost40 STAND_UNLOCK=stuck STAND_ROOM_COST=40
gripper_forward both STAND_UNLOCK=both
