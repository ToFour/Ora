#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/.piper-deps:${PIPER_SDK:-$HOME/LiveRUA/fast-piper/pyAgxArm-HEAD}${PYTHONPATH:+:$PYTHONPATH}"
exec "${PIPER_PYTHON:-$HOME/code/one_vla/.venv/bin/python}" -u scripts/piper_ui.py
