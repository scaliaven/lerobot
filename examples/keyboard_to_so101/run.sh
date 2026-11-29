#!/usr/bin/env bash
# Keyboard teleop for the SO-101 follower, using the port and ID from .env.
# Extra arguments pass through to teleoperate.py, e.g. --step=0.5.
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

if [[ -n "${PYTHON:-}" ]]; then
    RUNNER=("$PYTHON")
else
    RUNNER=(uv run python)
fi
exec "${RUNNER[@]}" examples/keyboard_to_so101/teleoperate.py \
    "--port=$ROBOT_PORT" "--id=$ROBOT_ID" "$@"
