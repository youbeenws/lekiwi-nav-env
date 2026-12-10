#!/bin/bash
# Paired S4 evaluation (S2 -> S4, num_envs=1, sim.reset per attempt -> identical S2 hand-offs across policies).
# User rules: env=1, step limits >= 2x training (S4 train 2000 -> 4000; S2 limits x2).
# An episode ends 300 steps after place_rest (a later topple in that window still turns it into place_then_topple).
# usage: run_s4_eval.sh <name> <s4_bc> <s4_resip|none> [n]
cd "$(dirname "$0")/../.."
export LEKIWI_USD_PATH=$HOME/lekiwi/lekiwi_robot.usd
NAME=${1:?name}; BC=${2:?bc}; RES=${3:?resip or none}; N=${4:-50}
thesis/scripts/run_isaac601.sh thesis/src/runner.py --headless --name "$NAME" --mode s2s4 --schedule async --split calibration \
  --n "$N" --num_envs 1 --s2_grip 0.25 --delay 1 --s2_rule nominal --s2_limit_mult 2 --s4_max 4000 --s4_stop_on_rest 300 --dest_mass 50 \
  --grasp_max_object_dist 0.50 --s4_policy bcresip --s4_bc "$BC" --s4_resip "$RES" --out_dir thesis/results \
  > "thesis/logs/${NAME}_$(date +%Y%m%d_%H%M%S).log" 2>&1
