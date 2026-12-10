#!/bin/bash
# Phase 0 R6: nominal S2->S4 under the user's eval rules — num_envs=1, limits x2 (S2 x2, S4 2000->4000).
# S2 grip 0.25 = S2 scale inside the combined S2->S3/S4 training chain (train_resip.py:1043), as in R5.
# S4 latches = eval_s3 batched train-mirror path (STATUS decision 13). Usage: run_r6.sh {50|601} [resip_ckpt_name]
cd "$(dirname "$0")/../.."
STACK=${1:?stack 50|601}; CK=${2:-resip_final}
export LEKIWI_USD_PATH=$HOME/lekiwi/lekiwi_robot.usd
NAME="r6_e1_${CK#resip_}"; [ "$STACK" = 601 ] && NAME="${NAME}_i601"
ARGS="--headless --name $NAME --mode s2s4 --schedule async --n 100 --num_envs 1 --s2_grip 0.25 --delay 1 --s2_rule nominal \
  --s2_limit_mult 2.0 --s4_max 4000 --dest_mass 50 --grasp_max_object_dist 0.50 --s4_resip checkpoints/resip_s3_v25/${CK}.pt"
LOG="thesis/logs/${NAME}_$(date +%Y%m%d_%H%M%S).log"
if [ "$STACK" = 601 ]; then
  thesis/scripts/run_isaac601.sh thesis/src/runner.py $ARGS > "$LOG" 2>&1
else
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab && export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1
  python thesis/src/runner.py $ARGS > "$LOG" 2>&1
fi
echo "$NAME exit=$?"
