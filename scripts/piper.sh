#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PIPER_SDK:-$HOME/LiveRUA/fast-piper/pyAgxArm-HEAD}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
if [[ $# == 0 ]]; then set -- --interactive; fi
exec "${PIPER_PYTHON:-$HOME/code/one_vla/.venv/bin/python}" -u scripts/piper_infer.py "$@"
