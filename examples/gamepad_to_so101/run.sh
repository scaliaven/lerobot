#!/usr/bin/env bash
# Gamepad teleop for the SO-101 follower, using the port and ID from .env.
# Extra arguments pass through to gym_manipulator, e.g. --env.fps=10.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$SCRIPT_DIR/.env"
[[ -f "$CONFIG" ]] || { echo "Copy $SCRIPT_DIR/.env.example to $CONFIG and edit it first." >&2; exit 1; }
# This is a user-owned Bash file; source only configurations you trust.
source "$CONFIG"
for NAME in ROBOT_PORT ROBOT_ID; do
    [[ -n "${!NAME:-}" ]] || { echo "Set $NAME in $CONFIG first." >&2; exit 1; }
done
cd "$SCRIPT_DIR/../.."

PYTHON="${PYTHON:-.venv-gamepad/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Missing $PYTHON. Run examples/gamepad_to_so101/setup.sh first." >&2; exit 1; }
exec "$PYTHON" -m lerobot.rl.gym_manipulator \
    --config_path=examples/gamepad_to_so101/so101_gamepad.json \
    "--env.robot.port=$ROBOT_PORT" "--env.robot.id=$ROBOT_ID" "$@"
