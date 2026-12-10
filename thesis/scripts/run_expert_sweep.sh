#!/bin/bash
# Place-expert grip-squeeze sweep (paired: same 12 calibration seeds, sim.reset -> identical S2 hand-offs).
cd "$(dirname "$0")/../.."
export LEKIWI_USD_PATH=$HOME/lekiwi/lekiwi_robot.usd
TAG=${1:?tag}; shift
for SQ in "$@"; do
  NAME="expert_${TAG}_sq${SQ}"
  thesis/scripts/run_isaac601.sh thesis/src/runner.py --headless --name "$NAME" --mode s2s4 --schedule async --n 12 --num_envs 1 \
    --s2_grip 0.25 --delay 1 --s2_rule nominal --s4_max 3000 --dest_mass 50 --grasp_max_object_dist 0.50 \
    --s4_policy expert --expert_squeeze "$SQ" --expert_tilt_gain 0.1 --out_dir thesis/data/diag \
    > "thesis/logs/${NAME}_$(date +%Y%m%d_%H%M%S).log" 2>&1
  echo "$NAME exit=$?"
done
