#!/bin/bash
# Stack A/B: S2 alone, env=1, limits x2, calibration seeds 100000..100099, identical settings.
# A = Isaac Sim 5.0 (env_isaaclab, physics-only headless), B = Isaac Sim 6.0.1 (repair stack). Run sequentially.
cd "$(dirname "$0")/../.."
ARGS="--headless --mode s2only --schedule async --n 100 --num_envs 1 --s2_grip 0.30 --delay 1 --s2_rule nominal --s2_limit_mult 2.0"
export LEKIWI_USD_PATH=$HOME/lekiwi/lekiwi_robot.usd
( source ~/miniconda3/etc/profile.d/conda.sh && conda activate env_isaaclab && export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 && \
  python thesis/src/runner.py --name s2_e1_g030_d1_x2 $ARGS > "thesis/logs/s2_e1_g030_d1_x2_$(date +%Y%m%d_%H%M%S).log" 2>&1 )
echo "A(5.0) exit=$?"
thesis/scripts/run_isaac601.sh thesis/src/runner.py --name s2_e1_g030_d1_x2_i601 $ARGS > "thesis/logs/s2_e1_g030_d1_x2_i601_$(date +%Y%m%d_%H%M%S).log" 2>&1
echo "B(6.0.1) exit=$?"
