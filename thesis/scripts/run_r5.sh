#!/bin/bash
# Phase 0 R5: full nominal S2->S4 (async immediate hand-off, delay 1, S2 grip 0.25, S4 limit 2000, cup mass 50)
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LEKIWI_USD_PATH=~/lekiwi/lekiwi_robot.usd
for ck in resip_final resip_iter80; do
  name="r5_${ck#resip_}"
  python thesis/src/runner.py --headless --name "$name" --mode s2s4 --schedule async \
    --n 100 --num_envs 100 --s2_grip 0.25 --delay 1 --s2_rule nominal \
    --s4_max 2000 --dest_mass 50 --grasp_max_object_dist 0.50 \
    --s4_resip "checkpoints/resip_s3_v25/${ck}.pt" \
    > "thesis/logs/${name}_$(date +%Y%m%d_%H%M%S).log" 2>&1
  echo "$name exit=$?"
done
