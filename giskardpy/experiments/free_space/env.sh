# Sourced by the scripts here: runs the code of the checkout this file is in.
FREE_SPACE_DIRECTORY="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
REPOSITORY="$(cd "$FREE_SPACE_DIRECTORY/../../.." && pwd)"
source /opt/ros/jazzy/setup.bash
[ -f "$HOME/ros2_ws/install/setup.bash" ] && source "$HOME/ros2_ws/install/setup.bash"
export CRAM_ORM_BUILD=never ROS_DOMAIN_ID=93
unset SEMANTIC_DIGITAL_TWIN_DATABASE_URI
for source_directory in "$REPOSITORY"/*/src "$REPOSITORY"/*/*/src; do
  [ -d "$source_directory" ] && PYTHONPATH="$source_directory:$PYTHONPATH"
done
export PYTHONPATH="$REPOSITORY:$PYTHONPATH"
ulimit -v 8000000
PY="${PY:-$HOME/venvs/cram-env/bin/python}"
export PATH="$(dirname "$PY"):$PATH"
