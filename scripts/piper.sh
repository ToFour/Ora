#!/usr/bin/env bash
set -euo pipefail
# Direct policy playback with a 5 mm TCP/gripper floor. No progress or inter-arm checks.
# --execute prepares both arms at joint-aligned Home before the policy observation.
# Read-only inference and --probe do not home or command the robot.
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/.piper-deps:${PIPER_SDK:-$HOME/LiveRUA/fast-piper/pyAgxArm-HEAD}${PYTHONPATH:+:$PYTHONPATH}"
exec "${PIPER_PYTHON:-$HOME/code/one_vla/.venv/bin/python}" -u scripts/piper_infer.py "$@"
