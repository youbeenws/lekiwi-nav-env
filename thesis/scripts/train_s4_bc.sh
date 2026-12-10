#!/bin/bash
# Retrain the 55D S4 place BC on scripted-expert demos (no noise/augmentation: memory rule feedback_bc_no_aug).
# Same architecture/hyper-parameters as the deployed dp_bc_skill3_55d_fixed_1e-4 (obs 55, act 9, horizon 16/8,
# down_dims 64-128-256, 100 diffusion iters, lr 1e-4, batch 256, EMA 0.995).
# usage: train_s4_bc.sh <demo.hdf5> <save_dir> [epochs]
cd "$(dirname "$0")/../.."
DEMO=${1:?demo hdf5}; OUT=${2:?save dir}; EP=${3:-300}
~/.local/share/isaac-render-repair/env/bin/python train_diffusion_bc.py --demo_path "$DEMO" --obs_dim 55 --act_dim 9 \
  --pred_horizon 16 --action_horizon 8 --down_dims 64 128 256 --num_diffusion_iters 100 --inference_steps 16 \
  --epochs "$EP" --batch_size 256 --lr 1e-4 --ema_decay 0.995 --save_every 50 --save_dir "$OUT" --save_name dp_bc.pt
