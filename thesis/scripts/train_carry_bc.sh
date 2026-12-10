#!/bin/bash
# Retrain the 39D carry BC on carry-expert demos (no noise/augmentation). Same architecture as dp_bc_carry_v4
# (obs 39, act 9, horizon 16/8, down_dims 64-128-256, 100 diffusion iters, lr 1e-4, batch 256, EMA 0.995, 300 epochs).
cd "$(dirname "$0")/../.."
DEMO=${1:?demo hdf5}; OUT=${2:?save dir}; EP=${3:-300}
~/.local/share/isaac-render-repair/env/bin/python train_diffusion_bc.py --demo_path "$DEMO" --obs_dim 39 --act_dim 9 \
  --pred_horizon 16 --action_horizon 8 --down_dims 64 128 256 --num_diffusion_iters 100 --inference_steps 16 \
  --epochs "$EP" --batch_size 256 --lr 1e-4 --ema_decay 0.995 --save_every 50 --save_dir "$OUT" --save_name dp_bc.pt
