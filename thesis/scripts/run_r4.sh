#!/bin/bash
# Phase 0 R4: S2 alone, gripper residual scale x action delay (calibration seeds, N=100)
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LEKIWI_USD_PATH=~/lekiwi/lekiwi_robot.usd
for cell in "0.30 1" "0.30 0" "0.25 1" "0.25 0"; do
  set -- $cell; g=$1; d=$2; name="r4_g${g/./}_d${d}"
  python thesis/src/runner.py --headless --name "$name" --mode s2only --schedule async \
    --n 100 --num_envs 100 --s2_grip "$g" --delay "$d" --s2_rule nominal \
    > "thesis/logs/${name}_$(date +%Y%m%d_%H%M%S).log" 2>&1
  echo "$name exit=$?"
done
