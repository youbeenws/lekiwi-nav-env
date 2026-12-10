#!/bin/bash
# Paired carry evaluation (S2 -> carry, num_envs=1, sim.reset; 6 seeded direction segments x 300 steps).
# usage: run_carry_eval.sh <name> <policy bcresip|hold|script> <carry_bc> <carry_resip|none> [n] [turn]
cd "$(dirname "$0")/../.."
export LEKIWI_USD_PATH=$HOME/lekiwi/lekiwi_robot.usd
NAME=${1:?}; POL=${2:?}; BC=${3:?}; RES=${4:?}; N=${5:-17}; TURN=${6:-0.33}
thesis/scripts/run_isaac601.sh thesis/src/runner.py --headless --name "$NAME" --mode s2carry --schedule async --split calibration \
  --n "$N" --num_envs 1 --s2_grip 0.25 --s2_lift_hold 400 --delay 1 --s2_rule nominal --dest_mass 50 --grasp_max_object_dist 0.50 \
  --carry_policy "$POL" --carry_bc "$BC" --carry_resip "$RES" --carry_turn "$TURN" --out_dir thesis/results \
  > "thesis/logs/${NAME}_$(date +%Y%m%d_%H%M%S).log" 2>&1
