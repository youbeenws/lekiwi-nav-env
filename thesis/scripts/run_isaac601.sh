#!/usr/bin/env bash
# Run a script on the Isaac Sim 6.0.1 stack (~/.local/share/isaac-render-repair: pip isaacsim 6.0.1 venv
# + Isaac Lab 2.2.0 source with import-path shims). Mirrors that stack's run.sh/run-capture.sh, but keeps
# LEKIWI_USD_PATH from the caller so both stacks load the same robot USD.
# Usage: thesis/scripts/run_isaac601.sh thesis/src/runner.py --headless ...
set -euo pipefail
repair_root="$HOME/.local/share/isaac-render-repair"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LEKIWI_LAB_LEGACY=1
export LEKIWI_USD_PATH="${LEKIWI_USD_PATH:-$HOME/lekiwi/lekiwi_robot.usd}"
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD ISAAC_PATH ISAACSIM_PATH EXP_PATH CARB_APP_PATH
cd "$(dirname "$0")/../.."
exec "$repair_root/env/bin/python" "$repair_root/capture_run.py" "$@" --experience "$repair_root/IsaacLab/apps/repair.python.kit"
