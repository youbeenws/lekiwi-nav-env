#!/usr/bin/env python3
"""How many env.sim.render() calls until the rgb annotators of RobotCams show the current state?
Captures a converged reference, drives the robot (base + arm) for some steps without rendering (as in the runners:
rendering happens only at judgment points), then renders one frame at a time and compares every annotator read with
the converged image of the new state and with the old reference."""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "thesis", "src"))
from isaaclab.app import AppLauncher  # noqa: E402

OBJ_DIR = os.path.expanduser("~/isaac-objects/mujoco_scanned_objects/models")
p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=60)
p.add_argument("--renders", type=int, default=10)
p.add_argument("--save_dir", default="", help="save the reference and the per-render frames as PNG (thesis figure)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from lekiwi_skill2_eval import Skill2Env, Skill2EnvCfg  # noqa: E402
from cams import RobotCams  # noqa: E402

cfg = Skill2EnvCfg()
cfg.scene.num_envs = 1
cfg.sim.device = "cuda:0"
cfg.enable_domain_randomization = False
cfg.episode_length_s = 3600.0
cfg.object_usd = f"{OBJ_DIR}/5_HTP/model_clean.usd"
cfg.dest_object_usd = f"{OBJ_DIR}/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd"
cfg.gripper_contact_prim_path = "/World/envs/env_.*/Robot/Moving_Jaw_08d_v1"
cfg.object_scale = 0.7
cfg.dest_object_scale = 0.56
env = Skill2Env(cfg=cfg)
cams = RobotCams(env)
env.reset()


def grab():
    out = {}
    for k in ("base", "wrist"):
        d = cams.annots[k].get_data()
        a = np.asarray(d)
        out[k] = a[..., :3].astype(np.float32) if a.ndim == 3 and a.size else None
    return out


def diff(a, b):
    if a is None or b is None:
        return float("nan")
    return float(np.abs(a - b).mean())


for trial in range(3):
    cams._pose_base()
    for _ in range(12):
        env.sim.render()
    ref = grab()
    act = torch.zeros(1, 9, device=env.device)
    act[0, 7] = 0.6                      # forward (body +y)
    act[0, 8] = 0.3 * (1 if trial % 2 == 0 else -1)
    act[0, 1] = -0.5 + 0.4 * trial        # arm1
    act[0, 5] = 0.8 if trial % 2 == 0 else -0.8
    for _ in range(args.steps):
        env.step(act)
    cams._pose_base()
    seq = []
    for i in range(args.renders + 6):
        env.sim.render()
        seq.append(grab())
    fin = seq[-1]
    if args.save_dir:
        from PIL import Image
        os.makedirs(args.save_dir, exist_ok=True)
        for k in ("base", "wrist"):
            if ref[k] is not None:
                Image.fromarray(ref[k].astype(np.uint8)).save(os.path.join(args.save_dir, f"t{trial}_{k}_before_move.png"))
            for i, x in enumerate(seq[: args.renders]):
                if x[k] is not None:
                    Image.fromarray(x[k].astype(np.uint8)).save(os.path.join(args.save_dir, f"t{trial}_{k}_render{i + 1:02d}.png"))
    print(f"[camlat] trial {trial}: after {args.steps} steps; per render i: |img_i - final| / |img_i - old ref|")
    for i, x in enumerate(seq[: args.renders]):
        print(f"[camlat]   render {i + 1}: base {diff(x['base'], fin['base']):6.2f} / {diff(x['base'], ref['base']):6.2f}"
              f"   wrist {diff(x['wrist'], fin['wrist']):6.2f} / {diff(x['wrist'], ref['wrist']):6.2f}")
print("[camlat] done")
os._exit(0)
