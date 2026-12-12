#!/usr/bin/env python3
"""Exp 2 runner (paper §5 2a/2b, §6-§7): S2 -> S4 from a lifted hand-off, S4 judgments and (2b) recovery.
num_envs = 1, sequential, bitwise deterministic per seed (sim.reset at every S2 hand-off attempt).

Hand-off (paper §4, Exp 2 = "lifted" condition, GT allowed): runner.py's S2 rules (nominal, limits x2, grip 0.25):
S2 attempts with seeded inits until the eval_s3 good_hold has lasted 200 steps; then the cup is respawned with the
seeded S4 draw (0.6-0.9 m, +-0.5 rad) and S4 starts. The S4 obs (55D), the phase latches and the GT statuses are
runner.py's (= eval_s3 batched path) line for line, for one env.

Budget: 6000 steps after the first hand-off for every arm (paper §5 2b). Success = place_rest latch reached and no
place_then_topple within the following 300 steps (runner.py --s4_stop_on_rest 300).
  judge none : one S4 attempt for the whole budget (J4-point image saved as the detection arms define it, no
               decision); a GT drop / topple ends it after 60 settle steps (eval_s3
               action[done] = 0; runner.py --s4_post_done 60). = Exp 2a data, plus images at the judgment points.
  judge X    : every 10 steps Js (phase index unchanged for T_stall steps and the object held; Exp2b: per phase,
               --t_stall_phase) and Jd (before release: object out of the gripper); J4 once the gripper has been
               measured open without contact for 20 steps after phase B started; the S4 attempt limit (Exp2b 2630).
               Rules (§7): Js / limit while held -> S4 restart (max 2); limit after release (release latch set, J4 not
               "not_placed") -> no recovery, the attempt runs on to the budget; Jd / J4 fail / limit while not held
               before release -> J3: toppled -> terminate, standing (or unknown) -> S2 restart
               -> re-grasp (S2 policy until GT hold 200, max 1400 steps) -> S4 restart (max 1 per row).
  S4 restart : the gripper target is kept (holding), the arm interpolates (joint targets) to the saved hand-off pose,
               the base drives (velocity commands) to 0.75 m from the cup as the S4 policy observes it (obs [21:24],
               no GT) with the cup at a seeded bearing |e| <= 0.3; not there within 600 steps -> recovery_timeout.
               Then the phase latches and the S4 DP are reset with the hand-off pose as init_pose (cup not respawned).
  Nothing is teleported during recovery; every recovery step counts against the 6000-step budget.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
except Exception:
    pass

from isaaclab.app import AppLauncher  # noqa: E402

OBJ_DIR = os.path.expanduser("~/isaac-objects/mujoco_scanned_objects/models")
p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--split", default="calibration")
p.add_argument("--n", type=int, default=100)
p.add_argument("--offset", type=int, default=0)
p.add_argument("--seed_list", default="")
p.add_argument("--judge", choices=["none", "gt", "exec", "vlm", "fusion"], default="none")
p.add_argument("--exec_thr", default=os.path.join(REPO, "thesis", "configs", "exec_thr.json"))
p.add_argument("--vlm_url", default="http://localhost:8000")
p.add_argument("--vlm_model", default="Qwen/Qwen3-VL-8B-Instruct")
p.add_argument("--prompt_dir", default=os.path.join(REPO, "thesis", "prompts", "v1"))
p.add_argument("--budget", type=int, default=6000)
p.add_argument("--s4_att_limit", type=int, default=2000)
p.add_argument("--t_stall", type=int, default=600)
p.add_argument("--t_stall_phase", default="",
               help="per-phase Js threshold 'A,B,C,D' (S4 phase index 0-3); overrides --t_stall. Exp2b: 2 x the mean "
                    "phase duration of the S4 BC v4 training demos (thesis/scripts/s4_demo_phase_stats.py)")
p.add_argument("--s2_regrasp_limit", type=int, default=1400)
p.add_argument("--delay", type=int, default=1)
p.add_argument("--s2_delay", type=int, default=-1,
               help="hand-off S2 only: action delay (C3 = 3); S4 then runs with --delay. -1 = --delay throughout")
p.add_argument("--s2_arm_noise", type=float, default=0.0,
               help="hand-off S2 only: sigma on the normalized arm actions (C3 = 0.02), stream as rec_runner")
p.add_argument("--s2_grip", type=float, default=0.25)
p.add_argument("--s2_limit_mult", type=float, default=2.0)
p.add_argument("--max_attempts", type=int, default=40)
p.add_argument("--s2_bc", default="checkpoints/dp_bc_small/dp_bc_epoch150.pt")
p.add_argument("--s2_resip", default="backup/appoachandlift/resip64%.pt")
p.add_argument("--s4_bc", default="checkpoints/thesis_s4bc_v4/dp_bc_epoch300.pt")
p.add_argument("--s4_resip", default="",
               help="S4 residual on top of --s4_bc (deployed baseline: 55D BC epoch500 + checkpoints/resip_s3_v25/"
                    "resip_final.pt); phase-dependent residual scales as runner.py s4_bcresip_action / eval_s3.py:300-349. "
                    "Default off = BC only (the thesis S4 policy)")
p.add_argument("--inference_steps", type=int, default=4)
p.add_argument("--object_usd", default=f"{OBJ_DIR}/5_HTP/model_clean.usd")
p.add_argument("--dest_object_usd", default=f"{OBJ_DIR}/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd")
p.add_argument("--gripper_contact_prim_path", default="/World/envs/env_.*/Robot/Moving_Jaw_08d_v1")
p.add_argument("--out_dir", default=os.path.join(REPO, "thesis", "results"))
p.add_argument("--cf_quant", type=float, default=0.0,
               help="round the contact-force magnitude in the S4 obs (index 24) to this grid (N). The GPU contact-force "
                    "sum differs in the last float32 digit from run to run; S4 obs carries it raw, so without rounding "
                    "the same seed diverges chaotically between runs (STATUS decision 25). 0 = off")
p.add_argument("--trace", type=int, default=1)
p.add_argument("--cams", type=int, default=0, help="save robot-camera images at judgment points (needs --enable_cameras)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402

from lekiwi_skill2_eval import Skill2Env, Skill2EnvCfg  # noqa: E402
from skill3_bc_obs import build_s3_bc_obs  # noqa: E402
from per_env_dp import load_dp, load_resip  # noqa: E402
import seeds as S  # noqa: E402
from judges import make_judge, UP_THR  # noqa: E402

# eval_s3.py:90-105 (runner.py)
S3_PHASE_B_DIST = 0.40
S3_PLACE_RADIUS = 0.18
S3_PLACE_MIN_GRIP = 0.45
S3_PLACE_MIN_UPRIGHT = 0.95
S3_REST_ARM_ERR = 0.45
S3_REST_GRIP_MAX = 0.15
S3_PLACE_OPEN_MIN_GRIP = 0.55
S3_MIN_PLACE_PHB_STEPS = 30
S3_MIN_PLACE_ARM1_DELTA = 1.0
S3_PLACE_DWELL_STEPS = 5
S3_PLACE_OPEN_DWELL_STEPS = 5
S3_REST_DWELL_STEPS = 5
REST_POSE = [-0.070, -0.207, 0.203, 0.121, 0.024]
PARK_OFFSET = (30.0, 0.0)
S2_MAX = int(round(900 * args.s2_limit_mult))
S2_NOLIFT = int(round(700 * args.s2_limit_mult))
STREAM_REC = 12
STREAM_JUDGE = 13
EVERY = 10

cfg = Skill2EnvCfg()
cfg.scene.num_envs = 1
cfg.sim.device = "cuda:0"   # cfg default = CPU PhysX (broken here)
cfg.enable_domain_randomization = False
cfg.arm_limit_write_to_sim = False
cfg.episode_length_s = 3600.0
cfg.max_dist_from_origin = 50.0
cfg.dr_action_delay_steps = args.delay if args.s2_delay < 0 else args.s2_delay
assert args.delay >= 1 and (args.s2_delay < 0 or args.s2_delay >= 1), "delay switching needs delays >= 1"
cfg.object_usd = os.path.expanduser(args.object_usd)
cfg.dest_object_usd = os.path.expanduser(args.dest_object_usd)
cfg.gripper_contact_prim_path = args.gripper_contact_prim_path
cfg.object_scale = 0.7
cfg.dest_object_scale = 0.56
cfg.dest_object_mass = 50.0
cfg.grasp_success_height = 100.0
cfg.grasp_max_object_dist = 0.50
cfg.dest_spawn_dist_min = 0.6
cfg.dest_spawn_dist_max = 0.9
env = Skill2Env(cfg=cfg)
dev = env.device
ARM5 = env.arm_idx[:5]
GRIP = env.arm_idx[5]
GTHR = float(env.cfg.grasp_gripper_threshold)
CTHR = float(env.cfg.grasp_contact_threshold)
MAXV, MAXW = float(env.cfg.max_lin_vel), float(env.cfg.max_ang_vel)
DEFAULT_Q6 = env.robot.data.default_joint_pos[0, list(env.arm_idx[:6])].clone()
rest_pose_t = torch.tensor(REST_POSE, device=dev)

s2_dp, s2_cfg = load_dp(args.s2_bc, dev, 1, args.inference_steps)
T_STALL_PH = [int(x) for x in args.t_stall_phase.split(",")] if args.t_stall_phase else [args.t_stall] * 4
assert len(T_STALL_PH) == 4, "--t_stall_phase needs 4 values (phases A, B, C, D)"
s2_res = load_resip(args.s2_resip, s2_cfg["obs_dim"], s2_cfg["act_dim"], dev)
s2_scale = torch.zeros(s2_cfg["act_dim"], device=dev)
s2_scale[0:5] = 0.20
s2_scale[5] = args.s2_grip
s2_scale[6:9] = 0.35
s4_dp, s4_cfg = load_dp(args.s4_bc, dev, 1, args.inference_steps)
s4_res = load_resip(args.s4_resip, s4_cfg["obs_dim"], s4_cfg["act_dim"], dev) if args.s4_resip else None
if s4_res is not None:   # runner.py:234-238
    AD4 = s4_cfg["act_dim"]
    sc_a = torch.zeros(AD4, device=dev); sc_a[6:9] = 0.40
    sc_b = torch.zeros(AD4, device=dev); sc_b[0:5] = 0.05; sc_b[6:9] = 0.20
    sc_c = torch.zeros(AD4, device=dev); sc_c[0:5] = 0.05; sc_c[5] = 0.50; sc_c[6:9] = 0.05
    sc_d = torch.zeros(AD4, device=dev); sc_d[0:5] = 0.10; sc_d[5] = 0.30; sc_d[6:9] = 0.05
ACTIVE = torch.ones(1, dtype=torch.bool, device=dev)

CAMS = None
if args.cams or args.judge in ("vlm", "fusion"):
    from cams import RobotCams  # noqa: E402
    from PIL import Image  # noqa: E402
    CAMS = RobotCams(env)
    IMG_DIR = os.path.join(REPO, "thesis", "data", "images", args.name)
    os.makedirs(IMG_DIR, exist_ok=True)
    img_meta = open(os.path.join(IMG_DIR, "meta.jsonl"), "a")


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    q = torch.zeros(yaw.shape[0], 4, device=dev)
    q[:, 0] = torch.cos(yaw * 0.5)
    q[:, 3] = torch.sin(yaw * 0.5)
    return q


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def robot_yaw() -> float:
    q = env.robot.data.root_quat_w[0]
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]).item(), 1 - 2 * (q[2] ** 2 + q[3] ** 2).item())


def upright() -> float:
    q = env.object_rigid.data.root_quat_w
    return float(quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0, 2].clamp(0, 1))


def upright_t() -> torch.Tensor:
    q = env.object_rigid.data.root_quat_w
    return quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=dev))[:, 2].clamp(0.0, 1.0)


def objz_t() -> torch.Tensor:
    return env.object_pos_w[:, 2] - env.scene.env_origins[:, 2]


def contact_t() -> torch.Tensor:
    return env._contact_force_per_env()


def seeded_s2_reset(init: dict) -> None:
    idt = torch.zeros(1, dtype=torch.long, device=dev)
    env.sim.reset()
    env._reset_idx(idt)
    root = env.robot.data.default_root_state[idt].clone()
    root[:, 0] += init["root_dx"]
    root[:, 1] += init["root_dy"]
    env.home_pos_w[idt] = root[:, :3]
    ang, dist = init["obj_angle"], init["obj_dist"]
    obj = torch.tensor([[root[0, 0] + dist * math.cos(ang), root[0, 1] + dist * math.sin(ang),
                         root[0, 2] + float(cfg.object_height)]], device=dev)
    env.object_pos_w[idt] = obj
    root[:, 3:7] = yaw_quat(torch.tensor([wrap(ang - math.pi / 2 + init["heading"])], device=dev))
    root[:, 7:] = 0.0
    env.robot.write_root_state_to_sim(root, idt)
    op = env.object_rigid.data.default_root_state[idt, :7].clone()
    op[:, :3] = obj
    op[:, 3:7] = yaw_quat(torch.tensor([init["obj_yaw"]], device=dev))
    env.object_rigid.write_root_pose_to_sim(op, env_ids=idt)
    env.object_rigid.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev), env_ids=idt)
    dr = env._dest_object_rigid
    dp_ = dr.data.default_root_state[idt, :7].clone()
    dp_[:, 0] = root[:, 0] + PARK_OFFSET[0]
    dp_[:, 1] = root[:, 1] + PARK_OFFSET[1]
    dp_[:, 2] = env.scene.env_origins[idt, 2]
    dp_[:, 3:7] = yaw_quat(torch.zeros(1, device=dev))
    dr.write_root_pose_to_sim(dp_, env_ids=idt)
    dr.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev), env_ids=idt)
    env.dest_object_pos_w[idt] = dp_[:, :3]
    env.scene.write_data_to_sim()
    env.sim.forward()


def seeded_dest_respawn(draw: dict) -> None:
    idt = torch.zeros(1, dtype=torch.long, device=dev)
    rpos = env.robot.data.root_pos_w[idt]
    rquat = env.robot.data.root_quat_w[idt]
    fwd = quat_apply(rquat, torch.tensor([[0.0, 1.0, 0.0]], device=dev))
    an = torch.tensor([draw["angle"]], device=dev)
    fx = fwd[:, 0] * torch.cos(an) - fwd[:, 1] * torch.sin(an)
    fy = fwd[:, 0] * torch.sin(an) + fwd[:, 1] * torch.cos(an)
    dr = env._dest_object_rigid
    pose = dr.data.default_root_state[idt, :7].clone()
    pose[:, 0] = rpos[:, 0] + fx * draw["dist"]
    pose[:, 1] = rpos[:, 1] + fy * draw["dist"]
    pose[:, 2] = rpos[:, 2] - 0.03
    pose[:, 3:7] = yaw_quat(torch.tensor([draw["yaw"]], device=dev))
    dr.write_root_pose_to_sim(pose, env_ids=idt)
    dr.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev), env_ids=idt)
    env.dest_object_pos_w[idt] = pose[:, :3]


def fresh_obs() -> torch.Tensor:
    env._cached_metrics = None
    o = env._get_observations()
    return o["policy"] if isinstance(o, dict) else o


def q_to_act(q6: torch.Tensor) -> torch.Tensor:
    if env._arm_action_limits_override is not None:
        lim = env._arm_action_limits_override[0]
    else:
        lim = env.robot.data.soft_joint_pos_limits[0, list(env.arm_idx[:6])]
    lo, hi = lim[..., 0], lim[..., 1]
    finite = torch.isfinite(lo) & torch.isfinite(hi) & ((hi - lo) > 1e-6)
    center = torch.where(finite, 0.5 * (lo + hi), torch.zeros_like(lo))
    half = torch.where(finite, 0.5 * (hi - lo), torch.ones_like(lo))
    return torch.where(finite, (q6 - center) / half, q6 / float(env.cfg.arm_action_scale)).clamp(-1.0, 1.0)


def s2_action(obs30: torch.Tensor) -> torch.Tensor:
    base = s2_dp.act_normalized(obs30, ACTIVE)
    nobs = torch.nan_to_num(s2_dp.normalizer(obs30, "obs", forward=True).clamp(-3, 3), nan=0.0)
    _, _, _, _, ra = s2_res.get_action_and_value(torch.cat([nobs, base], dim=-1))
    return s2_dp.normalizer(base + ra * s2_scale, "action", forward=False).clamp(-1, 1)


class BaseDrive:
    """Rate-limited scripted base P control to `dist` from a target, facing it with a heading offset. Input = the
    target position in the body frame (+x right, +y forward) as the policy observes it (no GT); the wz command sign is
    opposite to the measured yaw rate (place_expert.py)."""

    def __init__(self, dist, h_off):
        self.dist, self.h_off = dist, h_off
        self.v = torch.zeros(3, device=dev)

    def cmd(self, rel_b, enable=True):
        rx, ry = float(rel_b[0]), float(rel_b[1])
        dn = math.hypot(rx, ry)
        bearing = math.atan2(rx, ry)
        ex, ey = rx - rx * self.dist / max(dn, 1e-6), ry - ry * self.dist / max(dn, 1e-6)
        e_yaw = wrap(self.h_off - bearing)
        want = torch.zeros(3, device=dev)
        if enable:
            want[0] = max(-0.2, min(0.2, 1.0 * ex))
            want[1] = max(-0.2, min(0.2, 1.0 * ey))
            want[2] = max(-0.6, min(0.6, -1.5 * e_yaw))
        lim = torch.tensor([0.004, 0.004, 0.02], device=dev)
        self.v = self.v + (want - self.v).clamp(-lim, lim)
        done = abs(ex) < 0.03 and abs(ey) < 0.03 and abs(e_yaw) < 0.05
        return torch.stack([self.v[0] / MAXV, self.v[1] / MAXV, self.v[2] / MAXW]), done, dn


def dest_rel_b() -> torch.Tensor:
    """Cup position in the body frame = what the S4 policy observes (skill3_bc_obs: S4 obs [21:24])."""
    return quat_apply_inverse(env.robot.data.root_quat_w, env.dest_object_pos_w - env.robot.data.root_pos_w)[0]


class S2Restart:
    """rec_runner.Restart: open, arm to the S2 reset pose (joint targets), base (velocity commands) to 1.0 m from the
    object as the S2 policy observes it (obs [21:24]); not arrived within 600 steps -> recovery failed."""

    def __init__(self, seed, k_id):
        g = np.random.default_rng([int(seed), int(k_id), STREAM_REC])
        self.drive = BaseDrive(1.0, float(np.clip(g.normal(0.0, 0.3), -0.3, 0.3)))
        self.q0 = env.robot.data.joint_pos[0, list(env.arm_idx[:6])].clone()
        self.k = 0

    def act(self, obs30):
        k = self.k
        self.k += 1
        q = self.q0.clone()
        q[5] = 1.2 if k < 100 else 1.2 + (float(DEFAULT_Q6[5]) - 1.2) * min(1.0, (k - 100) / 30.0)
        if k >= 20:
            s = min(1.0, (k - 20) / 80.0)
            s = s * s * (3 - 2 * s)
            q[:5] = self.q0[:5] + (DEFAULT_Q6[:5] - self.q0[:5]) * s
        a = torch.zeros(9, device=dev)
        a[:6] = q_to_act(q)
        b, done, _ = self.drive.cmd(obs30[0, 21:23], enable=k >= 20)
        a[6:9] = b
        arrived = k >= 140 and done
        return a, arrived or k >= 600, not arrived and k >= 600


class S4Restart:
    """paper §7: keep holding, arm back to the saved hand-off pose (joint targets), base (velocity commands) to 0.75 m
    from the cup as the S4 policy observes it, bearing |e| <= 0.3; not arrived within 600 steps -> recovery failed."""

    def __init__(self, seed, k_id, handoff6):
        g = np.random.default_rng([int(seed), int(k_id), STREAM_REC + 1])
        self.drive = BaseDrive(0.75, float(np.clip(g.normal(0.0, 0.3), -0.3, 0.3)))
        self.q0 = env.robot.data.joint_pos[0, list(env.arm_idx[:6])].clone()
        self.g_tgt = float(env.robot.data.joint_pos_target[0, GRIP])
        self.h6 = handoff6.clone()
        self.k = 0

    def act(self, obs30):
        k = self.k
        self.k += 1
        s = min(1.0, k / 80.0)
        s = s * s * (3 - 2 * s)
        q = self.q0.clone()
        q[:5] = self.q0[:5] + (self.h6[:5] - self.q0[:5]) * s
        q[5] = self.g_tgt
        a = torch.zeros(9, device=dev)
        a[:6] = q_to_act(q)
        b, done, _ = self.drive.cmd(dest_rel_b()[:2], enable=k >= 10)
        a[6:9] = b
        arrived = k >= 90 and done
        return a, arrived or k >= 600, not arrived and k >= 600


# ── S4 latch state (runner.py s4_state_reset, N = 1) ──
st = {}


def s4_state_reset() -> None:
    for k in ("phase_a_active", "obs_a", "obs_c", "obs_d", "placed", "dropped", "toppled", "open_conf", "rest_reached",
              "s4_done"):
        st[k] = torch.zeros(1, dtype=torch.bool, device=dev)
    st["phase_a_active"][:] = True
    st["obs_a"][:] = True
    for k in ("rise_ct", "near_ct", "open_ct", "retract_ct", "place_dwell", "open_dwell", "rest_dwell", "phase_a_steps"):
        st[k] = torch.zeros(1, dtype=torch.long, device=dev)
    for k in ("phb_start", "stable_step", "open_step", "rest_step", "finish", "place_step"):
        st[k] = torch.full((1,), -1, dtype=torch.long, device=dev)
    st["arm1_b"] = torch.full((1,), float("nan"), device=dev)
    st["objz_b"] = torch.full((1,), float("nan"), device=dev)
    st["arm1_max_b"] = torch.full((1,), -999.0, device=dev)
    st["min_src"] = torch.full((1,), 10.0, device=dev)
    st["max_grip"] = torch.zeros(1, device=dev)
    st["min_objz"] = torch.ones(1, device=dev)


def s4_pre(kk: torch.Tensor, init_pose6: torch.Tensor, obs30: torch.Tensor) -> torch.Tensor:
    """runner.py S4 pre-step (eval_s3.py:653-735) for one env; returns the BC action."""
    base_dst = torch.norm(env.robot.data.root_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)
    to_b = st["phase_a_active"] & (base_dst <= S3_PHASE_B_DIST)
    if to_b.any():
        jp_now = env.robot.data.joint_pos
        st["arm1_b"][to_b] = jp_now[to_b, env.arm_idx[1]]
        st["objz_b"][to_b] = objz_t()[to_b]
        st["phb_start"][to_b] = kk[to_b]
        st["phase_a_active"][to_b] = False
    arm1_pre = env.robot.data.joint_pos[:, env.arm_idx[1]]
    grip_pre = env.robot.data.joint_pos[:, GRIP]
    holding_pre = contact_t() > CTHR
    rising = arm1_pre > (init_pose6[:, 1] + 0.10)
    st["rise_ct"][rising & st["obs_a"]] += 1
    st["rise_ct"][~rising] = 0
    near_b = base_dst <= 0.40
    nm = st["obs_a"] & (base_dst < 0.45)
    st["near_ct"][nm] += 1
    st["near_ct"][~nm] = 0
    st["obs_a"][((st["rise_ct"] >= 5) & near_b) | (st["near_ct"] >= 300)] = False
    in_b = (~st["obs_a"]) & (~st["obs_c"])
    src_h = objz_t()
    sdxy = torch.norm(env.object_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)
    lowered = in_b & holding_pre & (grip_pre < GTHR) & (src_h < 0.058) & (sdxy < 0.25)
    st["open_ct"][lowered] += 1
    st["open_ct"][~lowered & in_b] = 0
    st["obs_c"][st["open_ct"] >= 5] = True
    in_c = st["obs_c"] & (~st["obs_d"])
    rest_d = torch.norm(env.robot.data.joint_pos[:, ARM5] - rest_pose_t.unsqueeze(0), dim=-1)
    ready = in_c & (rest_d < 0.70) & (grip_pre < 0.05)
    st["retract_ct"][ready] += 1
    st["retract_ct"][~ready & in_c] = 0
    st["obs_d"][st["retract_ct"] >= 3] = True
    place_flag = (st["obs_c"] | st["obs_d"]).float()
    release_latch = st["obs_c"] | st["obs_d"]
    retract_latch = st["obs_d"].clone()
    s4_obs = build_s3_bc_obs(env, obs30, init_pose6, st["obs_a"].float(), obs_dim=s4_cfg["obs_dim"],
                             place_open_flag=place_flag, release_phase_flag=release_latch.float(),
                             retract_started_flag=retract_latch.float(),
                             release_xy_thresh=0.16, release_ee_z_thresh=0.09, retract_grip_thresh=0.90)
    if args.cf_quant > 0:   # S4 obs [24] = raw contact-force magnitude; see --cf_quant
        s4_obs[:, 24] = torch.round(s4_obs[:, 24] / args.cf_quant) * args.cf_quant
    base = torch.nan_to_num(s4_dp.act_normalized(s4_obs, ACTIVE), nan=0.0)
    if s4_res is None:
        a4 = s4_dp.normalizer(base, "action", forward=False)
    else:                  # runner.py s4_bcresip_action (eval_s3 get_s3_action), one env
        nobs = torch.nan_to_num(s4_dp.normalizer(s4_obs, "obs", forward=True).clamp(-3, 3), nan=0.0)
        _, _, _, _, ra = s4_res.get_action_and_value(torch.cat([nobs, base], dim=-1))
        ra = torch.clamp(ra, -1.0, 1.0)
        is_a, is_d = st["phase_a_active"], st["obs_d"]
        is_c = st["obs_c"] & (~is_d)
        is_b = (~is_a) & (~is_c) & (~is_d)
        sc = torch.zeros(1, s4_cfg["act_dim"], device=dev)
        sc[is_a] = sc_a; sc[is_b] = sc_b; sc[is_c] = sc_c; sc[is_d] = sc_d
        sc[is_b & (src_h < 0.06) & (upright_t() > 0.90) & (base_dst < 0.40), 5] = 0.50
        nact = base + ra * sc
        nact[:, 5] = torch.clamp(nact[:, 5], -1.0, 1.0)
        a4 = s4_dp.normalizer(nact, "action", forward=False)
    a4[st["obs_d"], 6:9] = 0.0
    st["_retract_latch"] = retract_latch
    return a4.clamp(-1, 1)


def s4_post(kk: torch.Tensor, objz: torch.Tensor, grip: torch.Tensor, has_contact: torch.Tensor) -> None:
    """runner.py S4 post-step (eval_s3.py:724-843) for one env."""
    active = ~st["s4_done"]
    src_dst = torch.norm(env.object_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)
    upr = upright_t()
    arm1 = env.robot.data.joint_pos[:, env.arm_idx[1]]
    arm_now = env.robot.data.joint_pos[:, ARM5]
    arm_rest = env.robot.data.default_joint_pos[:, ARM5]
    arm_rest_err = torch.sqrt(torch.sum((arm_now - arm_rest) ** 2, dim=-1))
    st["min_objz"] = torch.where(active, torch.minimum(st["min_objz"], objz), st["min_objz"])
    st["max_grip"] = torch.where(active, torch.maximum(st["max_grip"], grip), st["max_grip"])
    st["min_src"] = torch.where(active, torch.minimum(st["min_src"], src_dst), st["min_src"])
    st["phase_a_steps"] += (active & st["phase_a_active"]).long()
    pbm = active & (~st["phase_a_active"])
    st["arm1_max_b"] = torch.where(pbm, torch.maximum(st["arm1_max_b"], arm1), st["arm1_max_b"])
    cand = (active & (src_dst < S3_PLACE_RADIUS) & (~has_contact) & (objz > 0.029) & (objz < 0.05)
            & (upr > S3_PLACE_MIN_UPRIGHT) & (grip > S3_PLACE_MIN_GRIP) & (kk > 50)
            & (st["phb_start"] >= 0) & ((kk - st["phb_start"]) >= S3_MIN_PLACE_PHB_STEPS)
            & ((arm1 - st["arm1_b"]) > S3_MIN_PLACE_ARM1_DELTA))
    st["place_dwell"] = torch.where(cand, st["place_dwell"] + 1, torch.zeros_like(st["place_dwell"]))
    stable_now = cand & (st["place_dwell"] >= S3_PLACE_DWELL_STEPS)
    newp = stable_now & (~st["placed"])
    st["placed"] |= newp
    st["stable_step"][newp] = kk[newp]
    st["place_step"][newp & (st["place_step"] < 0)] = kk[newp & (st["place_step"] < 0)]
    oc = st["placed"] & stable_now & (~has_contact) & (upr > S3_PLACE_MIN_UPRIGHT) & (grip > S3_PLACE_OPEN_MIN_GRIP)
    st["open_dwell"] = torch.where(oc, st["open_dwell"] + 1, torch.zeros_like(st["open_dwell"]))
    newo = oc & (st["open_dwell"] >= S3_PLACE_OPEN_DWELL_STEPS) & (~st["open_conf"])
    st["open_conf"] |= newo
    st["open_step"][newo] = kk[newo]
    rc = (st["placed"] & st["open_conf"] & st["_retract_latch"] & (~has_contact) & (arm_rest_err < S3_REST_ARM_ERR)
          & (grip < S3_REST_GRIP_MAX) & (upr > S3_PLACE_MIN_UPRIGHT))
    st["rest_dwell"] = torch.where(rc, st["rest_dwell"] + 1, torch.zeros_like(st["rest_dwell"]))
    newr = rc & (st["rest_dwell"] >= S3_REST_DWELL_STEPS) & (~st["rest_reached"])
    st["rest_reached"] |= newr
    st["rest_step"][newr] = kk[newr]
    topple_now = (active & st["placed"] & (~stable_now) & (st["stable_step"] >= 0) & (kk > st["stable_step"]) & (objz < 0.029))
    newt = topple_now & (~st["s4_done"])
    st["toppled"] |= newt
    st["s4_done"] |= newt
    st["finish"][newt] = kk[newt]
    thr = torch.where(st["phase_a_active"], torch.full_like(objz, 0.04), torch.full_like(objz, 0.029))
    drop_now = active & (~st["placed"]) & (objz < thr) & (kk > 10)
    newd = drop_now & (~st["s4_done"])
    st["dropped"] |= newd
    st["s4_done"] |= newd
    st["finish"][newd] = kk[newd]


def s4_status() -> str:
    if bool(st["toppled"][0]):
        return "place_then_topple"
    if bool(st["rest_reached"][0]):
        return "place_rest"
    if bool(st["open_conf"][0]):
        return "place_open"
    if bool(st["placed"][0]):
        return "place"
    if bool(st["dropped"][0]):
        return "drop"
    return "timeout"


def save_images(seed, ev):
    if not args.cams:
        return
    ims = CAMS.capture()
    stem = f"{seed}_{ev['t']:05d}_{ev['pt']}"
    files = {}
    for k, im in ims.items():
        if im is not None:
            Image.fromarray(im).save(os.path.join(IMG_DIR, f"{stem}_{k}.png"))
            files[k] = f"{stem}_{k}.png"
    img_meta.write(json.dumps({"seed": seed, "run": args.name, **ev, "files": files}) + "\n")
    img_meta.flush()


# ── output ──
os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, f"{args.name}.jsonl")
cfg_path = os.path.join(args.out_dir, f"{args.name}.config.json")
ep_seeds = ([int(x) for x in args.seed_list.split(",") if x.strip()] if args.seed_list
            else S.episode_seeds(args.split, args.n, args.offset))
done_seeds = set()
if os.path.exists(out_path):
    for line in open(out_path):
        try:
            done_seeds.add(json.loads(line)["seed"])
        except Exception:
            pass
pending = [s_ for s_ in ep_seeds if s_ not in done_seeds]
json.dump({**{k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
           "git": git_hash(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, open(cfg_path, "w"), indent=1)
TRACE_DIR = os.path.join(REPO, "thesis", "data", "traces", args.name)
if args.trace:
    os.makedirs(TRACE_DIR, exist_ok=True)
TRACE_COLS = ["t", "mode", "k_att", "grip", "grip_tgt", "cf", "objz", "upright", "cup_dxy", "phase", "base_dst",
              "obs_a", "obs_c", "obs_d", "placed", "rest", "block"]
print(f"[rec4] {args.name}: judge={args.judge} pending={len(pending)} budget={args.budget}")
out_fh = open(out_path, "a")
S2M, S4M, R2, R4 = 0, 1, 2, 3
obs, _ = env.reset()
t_start = time.time()
tot = 0


def roll(q):
    return float(np.mean(q)) if len(q) else 0.0


def set_delay(d):
    """Change the env's action delay between phases (--s2_delay). Keeps the most recent queued actions, so the
    next applied action is the one issued d steps ago; padding (longer delay) repeats nothing (zeros, as after reset)."""
    buf = env._action_delay_buf
    if buf.shape[0] == d:
        return
    if d < buf.shape[0]:
        env._action_delay_buf = buf[-d:].clone()
    else:
        env._action_delay_buf = torch.cat([torch.zeros_like(buf[:1]).repeat(d - buf.shape[0], 1, 1), buf], dim=0)


STREAM_COND = 11      # = rec_runner's C2/C3 noise stream


for n_ep, seed in enumerate(pending):
    # ---------- hand-off: runner.py S2 rules until GT hold 200 ----------
    s2_log = []
    handed = False
    if args.s2_delay >= 1:
        set_delay(args.s2_delay)
    gcond = np.random.default_rng([int(seed), 0, STREAM_COND]) if args.s2_arm_noise > 0 else None
    for attempt in range(args.max_attempts):
        seeded_s2_reset(S.draw_s2_init(seed, attempt, dist_min=0.8, dist_max=1.2, heading_std=0.3, heading_clip=0.5))
        s2_dp.reset_envs([0], [S.dp_seed(seed, attempt, S.STREAM_S2_DP)])
        obs = fresh_obs()
        cnt, st2 = 0, None
        for t2 in range(1, S2_MAX + 1):
            a2 = s2_action(obs)
            if gcond is not None:
                a2 = a2.clone()
                a2[0, :5] = (a2[0, :5] + torch.tensor(gcond.normal(0.0, args.s2_arm_noise, 5), dtype=a2.dtype,
                                                      device=dev)).clamp(-1, 1)
            obs_d, _, ter, tru, _ = env.step(a2)
            obs = obs_d["policy"] if isinstance(obs_d, dict) else obs_d
            tot += 1
            if bool((ter | tru).any()):
                st2 = "env_reset"
                break
            grip = float(env.robot.data.joint_pos[0, GRIP])
            oz = float(objz_t()[0])
            good = grip < GTHR and float(contact_t()[0]) > CTHR and oz > 0.05
            cnt = cnt + 1 if good else 0
            if cnt >= 200:
                st2 = "success"
                break
            if (t2 - 1) > 20 and oz < 0.026:
                st2 = "topple"
                break
            if t2 == S2_NOLIFT and oz < 0.04:
                st2 = "nolift"
                break
        s2_log.append({"attempt": attempt, "s2_status": st2 or "timeout", "s2_steps": t2})
        if st2 == "success":
            handed = True
            break
    if not handed:
        out_fh.write(json.dumps({"seed": seed, "status": "s2_exhausted", "success": False, "s2_attempts": s2_log}) + "\n")
        out_fh.flush()
        continue
    # ---------- S4 ----------
    if args.s2_delay >= 1:
        set_delay(args.delay)
    handoff6 = torch.cat([env.robot.data.joint_pos[0, ARM5], env.robot.data.joint_pos[0, GRIP:GRIP + 1]])
    init_pose6 = handoff6.view(1, 6).clone()
    seeded_dest_respawn(S.draw_s4_init(seed, attempt))
    s4_att = 0
    s4_dp.reset_envs([0], [S.dp_seed(seed, attempt, S.STREAM_S4_DP)])
    s4_state_reset()
    obs = fresh_obs()
    judge = None if args.judge == "none" else make_judge(
        args.judge, seed=S.dp_seed(seed, 0, STREAM_JUDGE), thr_path=args.exec_thr, vlm_url=args.vlm_url,
        vlm_model=args.vlm_model, prompt_dir=args.prompt_dir)
    thr = json.load(open(args.exec_thr))
    mode, rec, after_rec = S4M, None, None
    k_att = 0
    kk = torch.zeros(1, dtype=torch.long, device=dev)
    ph_prev, ph_since = -1, 0
    held_off, open_free = 0, 0
    j4_done = False
    gq = collections.deque(maxlen=5)
    n_s4r, n_drop, n_j4 = 0, 0, 0
    events, recs, rows = [], [], []
    status, success_t, rest_t = None, -1, -1
    s2_cnt, s2_t, s2_top = 0, 0, 0
    post_done = -1
    for t in range(args.budget):
        a = torch.zeros(1, 9, device=dev)
        if mode == S4M:
            a4 = s4_pre(kk, init_pose6, obs)
            if not (args.judge == "none" and bool(st["s4_done"][0])):
                a = a4
        elif mode == S2M:
            a = s2_action(obs)
        else:
            a1, fin, rec_to = rec.act(obs)
            a = a1.view(1, 9)
        obs_d, _, ter, tru, _ = env.step(a)
        obs = obs_d["policy"] if isinstance(obs_d, dict) else obs_d
        tot += 1
        if bool((ter | tru).any()):
            status = "env_reset"
            break
        objz = objz_t()
        grip_t = env.robot.data.joint_pos[:, GRIP]
        cf_t = contact_t()
        has_c = cf_t > CTHR
        grip, cf, oz, up = float(grip_t[0]), float(cf_t[0]), float(objz[0]), upright()
        grip_tgt = float(env.robot.data.joint_pos_target[0, GRIP])
        gq.append(grip - grip_tgt)
        block = roll(gq)
        held = cf > CTHR and grip < GTHR
        held_off = 0 if held else held_off + 1
        if mode == S4M:
            s4_post(kk, objz, grip_t, has_c)
            kk += 1
            k_att += 1
        ph = 3 if bool(st["obs_d"][0]) else 2 if bool(st["obs_c"][0]) else 0 if bool(st["obs_a"][0]) else 1
        if args.trace:
            rows.append(np.array([t, mode, k_att, grip, grip_tgt, cf, oz, up,
                                  float(torch.norm(env.object_pos_w[0, :2] - env.dest_object_pos_w[0, :2])), ph,
                                  float(torch.norm(env.robot.data.root_pos_w[0, :2] - env.dest_object_pos_w[0, :2])),
                                  float(st["obs_a"][0]), float(st["obs_c"][0]), float(st["obs_d"][0]),
                                  float(st["placed"][0]), float(st["rest_reached"][0]), block], dtype=np.float32))
        # ---- success (GT, all arms): place_rest, then 300 steps without place_then_topple ----
        if bool(st["rest_reached"][0]) and rest_t < 0:
            rest_t = t + 1
        if rest_t > 0 and bool(st["toppled"][0]):
            status = "place_then_topple"
            break
        if rest_t > 0 and (t + 1 - rest_t) >= 300:
            status, success_t = "place_rest", rest_t
            break
        # ---- no-detection arm: eval_s3 semantics ----
        if args.judge == "none":
            # J4 point as the detection arms define it (image only, no decision): gripper open without contact for
            # 20 steps after phase B started. Successes reach it too, so Exp3 can judge J4 offline on both classes
            # (the "J4end" image below exists only for episodes that end through s4_done, i.e. failures).
            if mode == S4M and not j4_done:
                open_free = open_free + 1 if (grip > S3_PLACE_OPEN_MIN_GRIP and cf < CTHR
                                              and int(st["phb_start"][0]) >= 0) else 0
                if open_free >= 20:
                    j4_done = True
                    ev = {"pt": "J4", "t": t + 1, "k": k_att, "dec": "none",
                          "gt": "placed" if (bool(st["placed"][0]) and up >= UP_THR) else "not_placed"}
                    events.append(ev)
                    save_images(seed, {**ev, "upright": round(up, 3), "objz": round(oz, 3)})
            if bool(st["s4_done"][0]):
                if post_done < 0:
                    post_done = t + 1
                if t + 1 - post_done >= 60:
                    status = s4_status()
                    ev = {"pt": "J3s4" if status == "drop" else "J4end", "t": t + 1, "status": status,
                          "gt": ("standing" if up >= UP_THR else "toppled") if status == "drop"
                          else ("placed" if bool(st["placed"][0]) and up >= UP_THR else "not_placed")}
                    events.append(ev)
                    save_images(seed, {**ev, "upright": round(up, 3), "objz": round(oz, 3)})
                    break
            elif mode == S4M and ph != ph_prev:
                ph_prev, ph_since = ph, k_att
            elif mode == S4M and k_att - ph_since == T_STALL_PH[ph] and held:
                ev = {"pt": "Js", "t": t + 1, "gt": "stall", "phase": ph}
                events.append(ev)
                save_images(seed, {**ev, "upright": round(up, 3), "objz": round(oz, 3)})
            continue
        # ---- recovery modes ----
        if mode in (R2, R4):
            if fin:
                recs[-1].update({"steps": t + 1 - recs[-1]["t"], "upright_after": round(up, 3)})
                if up < UP_THR:
                    status = "toppled_during_recovery"
                    break
                if rec_to:
                    status = "recovery_timeout"   # did not reach the restart pose within 600 steps
                    break
                if mode == R2:            # S2 restart done -> re-grasp with the S2 policy
                    s2_dp.reset_envs([0], [S.dp_seed(seed, 100 + len(recs), S.STREAM_S2_DP)])
                    mode, s2_cnt, s2_t, s2_top = S2M, 0, 0, 0
                else:                     # S4 restart done -> S4 with the hand-off pose as init_pose
                    s4_att += 1
                    s4_dp.reset_envs([0], [S.dp_seed(seed, 100 + s4_att, S.STREAM_S4_DP)])
                    s4_state_reset()
                    kk[:] = 0
                    mode, k_att, ph_prev, ph_since, j4_done, held_off = S4M, 0, -1, 0, False, 0
            continue
        if mode == S2M:
            s2_t += 1
            good = grip < GTHR and cf > CTHR and oz > 0.05
            s2_cnt = s2_cnt + 1 if good else 0
            s2_top = s2_top + 1 if (up < UP_THR and not held) else 0
            if s2_top >= 100:             # GT (hand-off side of Exp 2): knocked over during the re-grasp
                status = "regrasp_toppled"
                break
            if s2_cnt >= 200:            # re-grasped (GT hand-off, Exp 2 condition) -> S4 restart
                rec = S4Restart(seed, len(recs), handoff6)
                recs.append({"t": t + 1, "kind": "s4_restart", "after": "regrasp"})
                mode = R4
            elif s2_t >= args.s2_regrasp_limit:
                status = "regrasp_failed"
                break
            continue
        # ---- S4 judgment points ----
        if ph != ph_prev:
            ph_prev, ph_since = ph, k_att
        if grip > S3_PLACE_OPEN_MIN_GRIP and cf < CTHR and int(st["phb_start"][0]) >= 0:
            open_free += 1
        else:
            open_free = 0
        bundle = {"good": held, "good_off_run": held_off, "upright": up, "grip": grip, "grip_tgt": grip_tgt,
                  "block_mean": block, "cf_mean": cf, "jd_check": 0,
                  "images": (lambda: CAMS.capture()) if CAMS is not None else {}}
        fail, why = None, None
        if not j4_done and open_free >= 20:
            j4_done = True
            gt4 = "placed" if (bool(st["placed"][0]) and up >= UP_THR) else "not_placed"
            d4 = judge.j4(bundle) if hasattr(judge, "j4") else (gt4 if args.judge == "gt" else "unknown")
            ev = {"pt": "J4", "t": t + 1, "k": k_att, "gt": gt4, "dec": d4}
            events.append(ev)
            save_images(seed, {**ev, "upright": round(up, 3), "objz": round(oz, 3)})
            if d4 == "not_placed":
                fail, why = "j4", "misplace"
        elif t % EVERY == 0:
            stuck = (k_att - ph_since) >= T_STALL_PH[ph]
            gts = stuck and held
            ds = ("stall" if (stuck and (held if args.judge == "gt" else block > thr["jd_block"])) else "ok") \
                if args.judge in ("gt", "exec", "fusion") else ("stall" if stuck and judge.jd(bundle) == "ok" else "ok")
            if gts or ds == "stall":
                events.append({"pt": "Js", "t": t + 1, "k": k_att, "gt": "stall" if gts else "ok", "dec": ds, "phase": ph})
                if ds == "stall":
                    save_images(seed, {**events[-1], "upright": round(up, 3), "objz": round(oz, 3)})
                    fail, why = "js", "stall"
            if fail is None and ph < 2 and k_att > 10:
                dd = judge.jd(bundle)
                gtd = "dropped" if held_off >= 5 else "ok"
                if dd == "dropped" or gtd == "dropped":
                    events.append({"pt": "Jd", "t": t + 1, "k": k_att, "gt": gtd, "dec": dd, "block": round(block, 4)})
                if dd == "dropped":
                    fail, why = "jd", "drop"
            if fail is None and k_att >= args.s4_att_limit:
                if held if args.judge == "gt" else block > thr["jd_block"]:
                    fail, why = "js", "limit_held"
                elif bool((st["obs_c"] | st["obs_d"])[0]):
                    # released (the policy's own release latch) and J4 did not say not_placed: no re-grasp of a bottle
                    # that was put down; the attempt runs on to the budget (user decision 12/12, STATUS 29)
                    if k_att - args.s4_att_limit < EVERY:
                        events.append({"pt": "limit", "t": t + 1, "k": k_att, "dec": "released_continue"})
                else:
                    fail, why = "jd", "limit_free"
        if fail is None:
            continue
        # ---- recovery rules (§7) ----
        if fail == "js":
            if n_s4r >= 2:
                status = "exhausted"
                break
            n_s4r += 1
            rec = S4Restart(seed, len(recs), handoff6)
            recs.append({"t": t + 1, "kind": "s4_restart", "after": why, "k": k_att})
            mode = R4
            continue
        s3 = judge.j3(bundle)
        ev3 = {"pt": "J3", "t": t + 1, "gt": "standing" if up >= UP_THR else "toppled", "dec": s3, "after": why,
               "held": held}
        events.append(ev3)
        save_images(seed, {**ev3, "upright": round(up, 3), "objz": round(oz, 3)})
        if s3 == "toppled":
            status = "terminated_toppled"
            break
        cnt_ = n_j4 if fail == "j4" else n_drop
        if cnt_ >= 1:
            status = "exhausted"
            break
        if fail == "j4":
            n_j4 += 1
        else:
            n_drop += 1
        rec = S2Restart(seed, len(recs))
        recs.append({"t": t + 1, "kind": "s2_restart", "after": why, "k": k_att})
        mode = R2
    if status is None:
        status = s4_status() if args.judge == "none" else ("budget_" + s4_status())
    steps = t + 1
    out_fh.write(json.dumps({"seed": seed, "judge": args.judge, "status": status, "success": status == "place_rest",
                             "success_t": success_t, "steps": steps, "saved": 0 if status == "place_rest" else args.budget - steps,
                             "s2_attempts": s2_log, "n_s4_restart": n_s4r, "n_drop_rec": n_drop, "n_j4_rec": n_j4,
                             "events": events, "recs": recs, "final_upright": round(upright(), 3),
                             "vlm_calls": getattr(judge, "log", None) if judge is not None else None}) + "\n")
    out_fh.flush()
    if args.trace and rows:
        np.savez_compressed(os.path.join(TRACE_DIR, f"{seed}.npz"), data=np.stack(rows), cols=np.array(TRACE_COLS))
    el = time.time() - t_start
    print(f"[rec4] ep {n_ep + 1}/{len(pending)} seed={seed} {status} t={steps} s2att={len(s2_log)} "
          f"recs={len(recs)} | {tot / max(el, 1e-6):.1f} steps/s")

out_fh.close()
c = json.load(open(cfg_path))
el = time.time() - t_start
c.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(el, 1), "steps": tot})
json.dump(c, open(cfg_path, "w"), indent=1)
print(f"[rec4] FINISHED {args.name}: {tot} steps in {el:.0f}s")
os._exit(0)
