#!/usr/bin/env bash
set -euo pipefail
# Require table, inter-arm and progress checks during execution.
# --execute prepares both arms at joint-aligned Home before the policy observation.
# Read-only inference and --probe do not home or command the robot.
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/.piper-deps:${PIPER_SDK:-$HOME/LiveRUA/fast-piper/pyAgxArm-HEAD}${PYTHONPATH:+:$PYTHONPATH}"
exec "${PIPER_PYTHON:-$HOME/code/one_vla/.venv/bin/python}" -u -m scripts.piper_checked "$@"
