#!/bin/bash
# Usage: tune.sh <output.jsonl> <first> <count> <method>... [hold]
# Runs all families, at most two at a time.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
source ./env.sh
output=$1 first=$2 count=$3; shift 3
for pair in "wall window" "clutter island"; do
  for family in $pair; do
    "$PY" bench.py "$family" "$first" "$count" "$output" "$@" > /dev/null 2> "/tmp/tune_$$_$family.err" &
  done
  wait
done
grep -hE "^\w*Error" /tmp/tune_$$_*.err; rm -f /tmp/tune_$$_*.err
"$PY" summarize_base.py "$output"
