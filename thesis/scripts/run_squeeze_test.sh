#!/bin/bash
# Paired grip-squeeze test of the place expert on given calibration seeds (num_envs=1, sim.reset -> identical hand-offs).
cd "$(dirname "$0")/../.."
export LEKIWI_USD_PATH=$HOME/lekiwi/lekiwi_robot.usd
TAG=${1:?tag}; SEEDS=${2:?seeds}; shift 2
for SQ in "$@"; do
  NAME="sqz_${TAG}_${SQ}"
  thesis/scripts/run_isaac601.sh thesis/src/runner.py --headless --name "$NAME" --mode s2s4 --schedule async --seed_list "$SEEDS" \
    --num_envs 1 --s2_grip 0.25 --delay 1 --s2_rule nominal --s4_max 2000 --s4_stop_on_rest 40 --dest_mass 50 \
    --grasp_max_object_dist 0.50 --s4_policy expert --expert_squeeze "$SQ" --out_dir thesis/data/diag \
    > "thesis/logs/${NAME}_$(date +%Y%m%d_%H%M%S).log" 2>&1
  echo "$NAME exit=$?"
done
