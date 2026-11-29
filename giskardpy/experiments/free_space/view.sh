#!/bin/bash
# Usage: view.sh run.py|push.py <arguments of that script>
# Runs a script with RViz output on the ROS domain of the calling shell.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
domain=${ROS_DOMAIN_ID:-0}
source ./env.sh
export ROS_DOMAIN_ID=$domain
script=$1; shift
exec "$PY" "$script" "$@" rviz
