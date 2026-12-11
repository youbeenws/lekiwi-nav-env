#!/usr/bin/env python3
"""Thesis runner (paper.md v3 Phase 0/1): seeded, per-env S2-only and S2->S4 evaluation.

The S2 and S4 logic mirrors eval_s3.py's batched path (eval_s3.py:480-1058) line by line.
Differences, all switchable and recorded in thesis/STATUS.md:
  * initial conditions and DP noise are drawn per (episode seed, attempt) -> paired across runs
  * per-env DP state (thesis/src/per_env_dp.py), so envs can start skills at different times
  * --schedule rounds  = eval_s3 semantics (lifted envs keep running S2 until the round's S2 ends,
                         retries start at round boundaries)
    --schedule async   = training semantics (hand-off right when the GT hold reaches 200,
                         a failed S2 attempt restarts immediately)
  * obs are recomputed after a mid-run reset (eval_s3 reused stale cached metrics)
  * env auto-resets (fell / out-of-bounds) are detected and the attempt marked "env_reset"

Usage (from repo root, env_isaaclab):
  python thesis/src/runner.py --headless --name r4_g030_d1 --mode s2only --s2_grip 0.30 --delay 1
"""
from __future__ import annotations

import argparse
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
p.add_argument("--name", required=True, help="run name; results go to <out_dir>/<name>.jsonl (resumable)")
p.add_argument("--mode", choices=["s2only", "s2s4", "s2carry"], required=True)
p.add_argument("--schedule", choices=["rounds", "async"], default="async")
p.add_argument("--split", default="calibration")
p.add_argument("--n", type=int, default=100)
p.add_argument("--offset", type=int, default=0)
p.add_argument("--num_envs", type=int, default=100)
p.add_argument("--delay", type=int, default=1, help="dr_action_delay_steps (train 1, eval_s3 0)")
p.add_argument("--s2_grip", type=float, default=0.30, help="S2 gripper residual scale")
p.add_argument("--s2_rule", choices=["evals3", "nominal"], default="nominal")
p.add_argument("--heading_std", type=float, default=0.3)
p.add_argument("--heading_clip", type=float, default=0.5)
p.add_argument("--obj_dist_min", type=float, default=0.8)
p.add_argument("--obj_dist_max", type=float, default=1.2)
p.add_argument("--grasp_max_object_dist", type=float, default=0.50, help="train 0.50, eval_s3 env default 0.25")
p.add_argument("--s2_bc", default="checkpoints/dp_bc_small/dp_bc_epoch150.pt")
p.add_argument("--s2_resip", default="backup/appoachandlift/resip64%.pt")
p.add_argument("--s4_bc", default="checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt")
p.add_argument("--s4_resip", default="checkpoints/resip_s3_v25/resip_final.pt")
p.add_argument("--s4_max", type=int, default=2000)
p.add_argument("--dest_mass", type=float, default=50.0, help="train 50, eval_s3 env default 0.54")
p.add_argument("--s2_lift_hold", type=int, default=200)
p.add_argument("--s2_limit_mult", type=float, default=1.0, help="multiply S2 step limits (max, nolift step); user rule: eval >= 2x training")
p.add_argument("--max_attempts", type=int, default=40)
p.add_argument("--inference_steps", type=int, default=4)
p.add_argument("--object_usd", default=f"{OBJ_DIR}/5_HTP/model_clean.usd")
p.add_argument("--dest_object_usd", default=f"{OBJ_DIR}/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd")
p.add_argument("--gripper_contact_prim_path", default="/World/envs/env_.*/Robot/Moving_Jaw_08d_v1")
p.add_argument("--out_dir", default=os.path.join(REPO, "thesis", "results"))
p.add_argument("--sim_reset", type=int, default=-1,
               help="full PhysX scene reset (sim.reset) at every S2 attempt start; 1/0, default on when num_envs == 1. "
                    "Without it PhysX internal state carries over and an episode depends on the previous ones (STATUS decision 15)")
p.add_argument("--sim_device", default="cuda:0", help="physics/env device (cuda:0 = training; cpu = CPU PhysX)")
p.add_argument("--torch_threads", type=int, default=0, help="torch.set_num_threads (0 = default)")
p.add_argument("--trace", type=int, default=-1,
               help="save a per-step state trace per episode to thesis/data/traces/<name>/<seed>.npz (1/0; default on when num_envs == 1)")
p.add_argument("--s4_policy", choices=["bcresip", "expert"], default="bcresip",
               help="expert = scripted GT place controller (thesis/src/place_expert.py) for demo generation")
p.add_argument("--expert_wp", default=os.path.join(REPO, "thesis", "skills", "place_waypoints.json"))
p.add_argument("--expert_squeeze", type=float, default=0.0)
p.add_argument("--expert_tilt_gain", type=float, default=0.1)
p.add_argument("--expert_target_jitter", type=float, nargs=4, default=None,
               help="x_lo x_hi y_lo y_hi (m): seeded per-episode offset of the expert's approach target (v3 demos)")
p.add_argument("--expert_setdown_rate", type=float, default=0.0,
               help="v4 set-down: ease-in lowering, then arm1 continues at max(terminal velocity, rate) rad/step until "
                    "touch (0 = v2/v3 static path end + 0.003 rad/step ramp)")
p.add_argument("--expert_pause_n", type=int, default=0,
               help="v4c: up to N seeded 8-16 step execution pauses during lowering/set-down; demos record the expert's "
                    "own (unpaused) action as the label")
p.add_argument("--s4_stop_on_rest", type=int, default=0,
               help=">0: end S4 this many steps after place_rest (demo collection; 0 = run to s4_max as in eval_s3)")
p.add_argument("--cams", type=int, default=0,
               help="num_envs=1, needs --enable_cameras: save robot-camera images at S4 judgment points (first Js stall, "
                    "S4 end = J4 / post-drop J3) with GT labels to thesis/data/images/<name>/")
p.add_argument("--s4_post_done", type=int, default=0,
               help="keep simulating this many steps (action 0) after an S4 drop/topple end event, for the settled state")
p.add_argument("--record_demos", default="", help="hdf5 path: save S4 (obs55, action) of place_rest episodes")
p.add_argument("--carry_policy", choices=["bcresip", "script", "hold"], default="bcresip",
               help="bcresip = deployed carry BC v4 + ResiP v6 (eval_vlm_rl); script = collect_carry demo generator "
                    "without noise; hold = scripted with velocity ramp + arm-hold feedback (thesis/src/carry_expert.py)")
p.add_argument("--carry_bc", default="checkpoints/dp_bc_carry_v4/dp_bc_epoch300.pt")
p.add_argument("--carry_resip", default="checkpoints/resip_carry_v6/resip_carry_iter240.pt")
p.add_argument("--carry_seg_steps", type=int, default=300, help="steps per direction segment (6 segments, seeded order)")
p.add_argument("--carry_speed", type=float, default=0.7, help="script/hold linear action (collect_carry 0.7 = 0.35 m/s)")
p.add_argument("--carry_squeeze", type=float, default=0.0, help="hold policy: gripper target tighter than the S2 target")
p.add_argument("--carry_turn", type=float, default=0.33, help="script/hold turn action (collect_carry 0.33)")
p.add_argument("--seed_list", default="", help="comma-separated episode seeds (overrides split/n/offset; duplicates allowed)")
p.add_argument("--dump_steps", type=int, default=0, help="diag: save obs/action/state of env 0 for the first K steps of each S2 attempt")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
if args.mode == "s2carry" and args.schedule != "async":
    raise SystemExit("--mode s2carry supports --schedule async only")
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402

from lekiwi_skill2_eval import Skill2Env, Skill2EnvCfg  # noqa: E402
from skill3_bc_obs import build_s3_bc_obs  # noqa: E402
from per_env_dp import load_dp, load_resip  # noqa: E402
import seeds as S  # noqa: E402

if args.torch_threads > 0:
    torch.set_num_threads(args.torch_threads)

# ── constants copied from eval_s3.py:90-105 ──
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
REST_POSE = [-0.070, -0.207, 0.203, 0.121, 0.024]  # eval_s3.py:615 (= train V15_REST_POSE)
PARK_OFFSET = (30.0, 0.0)  # cup parked away from the robot during S2 (STATUS decision 6)

S2_MAX = int(round((800 if args.s2_rule == "evals3" else 900) * args.s2_limit_mult))
S2_NOLIFT_STEP = None if args.s2_rule == "evals3" else int(round(700 * args.s2_limit_mult))

# ── Env (eval_s3.py:70-85 + switches) ──
cfg = Skill2EnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.sim.device = args.sim_device
cfg.enable_domain_randomization = False
cfg.arm_limit_write_to_sim = False
cfg.episode_length_s = 3600.0
cfg.max_dist_from_origin = 50.0
cfg.dr_action_delay_steps = args.delay
cfg.object_usd = os.path.expanduser(args.object_usd)
cfg.dest_object_usd = os.path.expanduser(args.dest_object_usd)
cfg.gripper_contact_prim_path = args.gripper_contact_prim_path
cfg.object_scale = 0.7
cfg.dest_object_scale = 0.56
cfg.dest_object_mass = args.dest_mass
cfg.grasp_success_height = 100.0
cfg.grasp_max_object_dist = args.grasp_max_object_dist
cfg.dest_spawn_dist_min = 0.6
cfg.dest_spawn_dist_max = 0.9
env = Skill2Env(cfg=cfg)
dev = env.device
N = args.num_envs
SIM_RESET = (N == 1) if args.sim_reset < 0 else bool(args.sim_reset)
if SIM_RESET and N != 1:
    raise SystemExit("--sim_reset needs num_envs == 1 (sim.reset resets every env)")
sim_reset_secs: list = []
TRACE = (N == 1) if args.trace < 0 else bool(args.trace)
TRACE_COLS = (["phase", "attempt", "k", "grip", "grip_tgt"] + [f"arm{j}" for j in range(5)] + [f"arm{j}_tgt" for j in range(5)]
              + ["cf", "good", "objz", "upright", "obj_x", "obj_y", "ee_obj", "base_x", "base_y", "base_yaw",
                 "base_vx", "base_vy", "base_wz"] + [f"act{j}" for j in range(9)]
              + ["obj_grasped", "s4_obs_a", "s4_obs_c", "s4_obs_d", "cup_dxy",
                 "up_bx", "up_by", "up_bz", "ee_bx", "ee_by", "ee_bz", "cup_bx", "cup_by", "obj_bx", "obj_by"])
trace_rows: list = [[] for _ in range(N)]
TRACE_DIR = os.path.join(REPO, "thesis", "data", "traces", args.name)
if TRACE:
    os.makedirs(TRACE_DIR, exist_ok=True)


def save_trace(i: int, seed: int) -> None:
    if not TRACE:
        return
    if trace_rows[i]:
        np.savez_compressed(os.path.join(TRACE_DIR, f"{seed}.npz"),
                            data=torch.stack(trace_rows[i]).numpy(), cols=np.array(TRACE_COLS))
    trace_rows[i] = []
ARM5 = env.arm_idx[:5]
GRIP = env.arm_idx[5]
CAMS = None
if args.cams:
    if N != 1:
        raise SystemExit("--cams needs num_envs == 1")
    from cams import RobotCams  # noqa: E402
    from PIL import Image  # noqa: E402
    CAMS = RobotCams(env)
    IMG_DIR = os.path.join(REPO, "thesis", "data", "images", args.name)
    os.makedirs(IMG_DIR, exist_ok=True)
    img_meta = open(os.path.join(IMG_DIR, "meta.jsonl"), "a")


def save_s4_images(i: int, pt: str, extra: dict) -> None:
    if CAMS is None:
        return
    ims = CAMS.capture()
    stem = f"{slot_ep[i]}_{int(s4_k[i]):05d}_{pt}"
    files = {}
    for k, im in ims.items():
        if im is not None:
            Image.fromarray(im).save(os.path.join(IMG_DIR, f"{stem}_{k}.png"))
            files[k] = f"{stem}_{k}.png"
    up_ = float(upright_all()[i])
    held_ = bool(contact_all()[i] > float(env.cfg.grasp_contact_threshold)) and bool(env.robot.data.joint_pos[i, GRIP] < 0.65)
    cupd = float(torch.norm(env.object_pos_w[i, :2] - env.dest_object_pos_w[i, :2]))
    img_meta.write(json.dumps({"seed": slot_ep[i], "run": args.name, "pt": pt, "k": int(s4_k[i]), "upright": round(up_, 3),
                               "held": held_, "cup_dxy": round(cupd, 3), "objz": round(float(objz_all()[i]), 3),
                               **extra, "files": files}) + "\n")
    img_meta.flush()

# ── Policies ──
s2_dp, s2_cfg = load_dp(args.s2_bc, dev, N, args.inference_steps)
s2_res = load_resip(args.s2_resip, s2_cfg["obs_dim"], s2_cfg["act_dim"], dev)
s2_scale = torch.zeros(s2_cfg["act_dim"], device=dev)
s2_scale[0:5] = 0.20
s2_scale[5] = args.s2_grip
s2_scale[6:9] = 0.35
if args.mode == "s2s4":
    s4_dp, s4_cfg = load_dp(args.s4_bc, dev, N, args.inference_steps)
    s4_res = None if args.s4_resip.lower() in ("", "none") else load_resip(args.s4_resip, s4_cfg["obs_dim"], s4_cfg["act_dim"], dev)
    AD = s4_cfg["act_dim"]
    sc_a = torch.zeros(AD, device=dev); sc_a[6:9] = 0.40
    sc_b = torch.zeros(AD, device=dev); sc_b[0:5] = 0.05; sc_b[6:9] = 0.20
    sc_c = torch.zeros(AD, device=dev); sc_c[0:5] = 0.05; sc_c[5] = 0.50; sc_c[6:9] = 0.05
    sc_d = torch.zeros(AD, device=dev); sc_d[0:5] = 0.10; sc_d[5] = 0.30; sc_d[6:9] = 0.05
    rest_pose_t = torch.tensor(REST_POSE, device=dev)
    if args.s4_policy == "expert":
        from place_expert import PlaceExpert  # noqa: E402
        expert = PlaceExpert(env, N, dev, args.expert_wp, squeeze=args.expert_squeeze, tilt_gain=args.expert_tilt_gain,
                             target_jitter=args.expert_target_jitter, setdown_rate=args.expert_setdown_rate,
                             pause_n=args.expert_pause_n)
demo_buf: list = [[] for _ in range(N)]
CARRY = 5
if args.mode == "s2carry":
    DIR_CMD = torch.tensor([[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]], dtype=torch.float32, device=dev)
    DIR_NAMES = ["FWD", "BWD", "LEFT", "RIGHT", "TL", "TR"]
    # collect_carry DIRECTIONS (action space): linear +-speed on x/y, turn: TURN LEFT = -turn, TURN RIGHT = +turn
    DIR_ACT = torch.tensor([[0, args.carry_speed, 0], [0, -args.carry_speed, 0], [-args.carry_speed, 0, 0],
                            [args.carry_speed, 0, 0], [0, 0, -args.carry_turn], [0, 0, args.carry_turn]],
                           dtype=torch.float32, device=dev)
    if args.carry_policy == "bcresip":
        c_dp, c_cfg = load_dp(args.carry_bc, dev, N, args.inference_steps)
        c_res = None if args.carry_resip.lower() in ("", "none") else load_resip(args.carry_resip, c_cfg["obs_dim"], c_cfg["act_dim"], dev)
        c_scale = torch.zeros(9, device=dev); c_scale[0:6] = 0.05   # eval_vlm_rl/eval_carry: arm+grip 0.05, base 0
    if args.carry_policy == "hold":
        from carry_expert import CarryExpert  # noqa: E402
        c_exp = CarryExpert(env, N, dev, squeeze=args.carry_squeeze)
    c_k = torch.zeros(N, dtype=torch.long, device=dev)
    c_init6 = torch.zeros(N, 6, device=dev)
    c_order = torch.zeros(N, 6, dtype=torch.long, device=dev)
    c_done = torch.zeros(N, dtype=torch.bool, device=dev)
    c_drop = torch.full((N,), -1, dtype=torch.long, device=dev)
    c_loss = torch.full((N,), -1, dtype=torch.long, device=dev)     # first step the eval_s3 good-hold breaks
    c_fell = torch.full((N,), -1, dtype=torch.long, device=dev)
    c_lin = torch.zeros(N, 6, device=dev); c_ang = torch.zeros(N, 6, device=dev); c_cnt = torch.zeros(N, 6, device=dev)
    c_minz = torch.full((N,), 9.0, device=dev); c_maxtilt = torch.zeros(N, device=dev)
    c_griperr = torch.zeros(N, device=dev); c_armerr = torch.zeros(N, device=dev)
    C_TOTAL = 6 * args.carry_seg_steps

    def c_dir_idx() -> torch.Tensor:
        seg = (c_k // args.carry_seg_steps).clamp(max=5)
        return c_order.gather(1, seg.view(-1, 1)).squeeze(1)


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


# ── helpers ──
def upright_all() -> torch.Tensor:
    q = env.object_rigid.data.root_quat_w
    up = quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(q.shape[0], -1))
    return up[:, 2].clamp(0.0, 1.0)


def objz_all() -> torch.Tensor:
    return env.object_pos_w[:, 2] - env.scene.env_origins[:, 2]


def contact_all() -> torch.Tensor:
    return env._contact_force_per_env()


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    q = torch.zeros(yaw.shape[0], 4, device=dev)
    q[:, 0] = torch.cos(yaw * 0.5)
    q[:, 3] = torch.sin(yaw * 0.5)
    return q


def seeded_s2_reset(ids: list[int], inits: list[dict]) -> None:
    """env._reset_idx (joints, buffers) then overwrite robot/object/cup poses with seeded draws,
    reproducing Skill2Env._reset_idx's distribution (lekiwi_skill2_eval.py:1925-2037)."""
    idt = torch.tensor(ids, dtype=torch.long, device=dev)
    if SIM_RESET:
        t_r = time.time()
        env.sim.reset()
        sim_reset_secs.append(time.time() - t_r)
    env._reset_idx(idt)
    f = lambda k: torch.tensor([d[k] for d in inits], dtype=torch.float32, device=dev)  # noqa: E731
    root = env.robot.data.default_root_state[idt].clone()
    root[:, 0] += f("root_dx")
    root[:, 1] += f("root_dy")
    env.home_pos_w[idt] = root[:, :3]
    ang, dist = f("obj_angle"), f("obj_dist")
    obj = torch.stack([root[:, 0] + dist * torch.cos(ang), root[:, 1] + dist * torch.sin(ang),
                       root[:, 2] + float(cfg.object_height)], dim=-1)
    env.object_pos_w[idt] = obj
    robot_yaw = ang - math.pi / 2 + f("heading")
    robot_yaw = torch.atan2(torch.sin(robot_yaw), torch.cos(robot_yaw))
    root[:, 3:7] = yaw_quat(robot_yaw)
    root[:, 7:] = 0.0
    env.robot.write_root_state_to_sim(root, idt)
    op = env.object_rigid.data.default_root_state[idt, :7].clone()
    op[:, :3] = obj
    op[:, 3:7] = yaw_quat(f("obj_yaw"))
    env.object_rigid.write_root_pose_to_sim(op, env_ids=idt)
    env.object_rigid.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=idt)
    dr = env._dest_object_rigid
    if dr is not None:
        dp_ = dr.data.default_root_state[idt, :7].clone()
        dp_[:, 0] = root[:, 0] + PARK_OFFSET[0]
        dp_[:, 1] = root[:, 1] + PARK_OFFSET[1]
        dp_[:, 2] = env.scene.env_origins[idt, 2]
        dp_[:, 3:7] = yaw_quat(torch.zeros(len(ids), device=dev))
        dr.write_root_pose_to_sim(dp_, env_ids=idt)
        dr.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=idt)
        env.dest_object_pos_w[idt] = dp_[:, :3]
    env.scene.write_data_to_sim()
    env.sim.forward()


def seeded_dest_respawn(ids: list[int], draws: list[dict]) -> None:
    """eval_s3.respawn_dest_for_env_ids with seeded dist/angle/yaw."""
    idt = torch.tensor(ids, dtype=torch.long, device=dev)
    rpos = env.robot.data.root_pos_w[idt]
    rquat = env.robot.data.root_quat_w[idt]
    fwd = quat_apply(rquat, torch.tensor([[0.0, 1.0, 0.0]], device=dev).expand(len(ids), -1))
    dist = torch.tensor([d["dist"] for d in draws], device=dev)
    an = torch.tensor([d["angle"] for d in draws], device=dev)
    fx = fwd[:, 0] * torch.cos(an) - fwd[:, 1] * torch.sin(an)
    fy = fwd[:, 0] * torch.sin(an) + fwd[:, 1] * torch.cos(an)
    dr = env._dest_object_rigid
    pose = dr.data.default_root_state[idt, :7].clone()
    pose[:, 0] = rpos[:, 0] + fx * dist
    pose[:, 1] = rpos[:, 1] + fy * dist
    pose[:, 2] = rpos[:, 2] - 0.03
    pose[:, 3:7] = yaw_quat(torch.tensor([d["yaw"] for d in draws], device=dev))
    dr.write_root_pose_to_sim(pose, env_ids=idt)
    dr.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=idt)
    env.dest_object_pos_w[idt] = pose[:, :3]


def fresh_obs() -> torch.Tensor:
    env._cached_metrics = None
    o = env._get_observations()
    return o["policy"] if isinstance(o, dict) else o


def s2_action(obs30: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """eval_s3.get_s2_action with per-env DP."""
    base = s2_dp.act_normalized(obs30, active)
    nobs = torch.nan_to_num(s2_dp.normalizer(obs30, "obs", forward=True).clamp(-3, 3), nan=0.0)
    _, _, _, _, ra = s2_res.get_action_and_value(torch.cat([nobs, base], dim=-1))
    act = s2_dp.normalizer(base + ra * s2_scale, "action", forward=False).clamp(-1, 1)
    act[~active] = 0.0
    return act


# ── per-env state ──
IDLE, S2, S2_WAIT, S4, DONE_WAIT = 0, 1, 2, 3, 4
phase = torch.zeros(N, dtype=torch.long, device=dev)
slot_ep = [-1] * N           # index into episode list
slot_attempt = [0] * N
s2_t = torch.zeros(N, dtype=torch.long, device=dev)
s2_cnt = torch.zeros(N, dtype=torch.long, device=dev)
s2_first_hold = torch.full((N,), -1, dtype=torch.long, device=dev)
# longest consecutive hold runs (for comparing with the training SR = held >=15 consecutive steps)
s2_maxrun = torch.zeros(N, dtype=torch.long, device=dev)    # eval_s3 good_hold run
s2_grun = torch.zeros(N, dtype=torch.long, device=dev)      # env.object_grasped & objZ>0.05 run
s2_maxgrun = torch.zeros(N, dtype=torch.long, device=dev)
s2_minz = torch.full((N,), 9.0, device=dev)
s2_maxz = torch.zeros(N, device=dev)
s2_status: list[str | None] = [None] * N
dump_cur: list = []   # --dump_steps diag rows for env 0 (current attempt)
dumps: list = []
s2_success_t = [-1] * N

if args.mode == "s2s4":
    s4_k = torch.zeros(N, dtype=torch.long, device=dev)
    init_pose6 = torch.zeros(N, 6, device=dev)

    def zb():
        return torch.zeros(N, dtype=torch.bool, device=dev)

    def zl(v=0):
        return torch.full((N,), v, dtype=torch.long, device=dev)

    def zf(v=0.0):
        return torch.full((N,), v, dtype=torch.float32, device=dev)

    st = {}

    def s4_state_reset(ids_t: torch.Tensor) -> None:
        if not st:
            for k in ("phase_a_active", "obs_a", "obs_c", "obs_d", "placed", "dropped", "toppled",
                      "open_conf", "rest_reached", "s4_done"):
                st[k] = zb()
            for k in ("rise_ct", "near_ct", "open_ct", "retract_ct", "place_dwell", "open_dwell", "rest_dwell"):
                st[k] = zl(0)
            for k in ("phb_start", "stable_step", "open_step", "rest_step", "finish", "place_step"):
                st[k] = zl(-1)
            st["arm1_b"] = zf(float("nan")); st["objz_b"] = zf(float("nan"))
            st["arm1_max_b"] = zf(-999.0); st["min_src"] = zf(10.0); st["max_grip"] = zf(0.0)
            st["min_objz"] = zf(1.0); st["phase_a_steps"] = zl(0)
        for k in ("obs_c", "obs_d", "placed", "dropped", "toppled", "open_conf", "rest_reached", "s4_done"):
            st[k][ids_t] = False
        st["phase_a_active"][ids_t] = True
        st["obs_a"][ids_t] = True
        for k in ("rise_ct", "near_ct", "open_ct", "retract_ct", "place_dwell", "open_dwell", "rest_dwell", "phase_a_steps"):
            st[k][ids_t] = 0
        for k in ("phb_start", "stable_step", "open_step", "rest_step", "finish", "place_step"):
            st[k][ids_t] = -1
        st["arm1_b"][ids_t] = float("nan"); st["objz_b"][ids_t] = float("nan")
        st["arm1_max_b"][ids_t] = -999.0; st["min_src"][ids_t] = 10.0; st["max_grip"][ids_t] = 0.0
        st["min_objz"][ids_t] = 1.0
        s4_k[ids_t] = 0

    s4_state_reset(torch.arange(0, 0, device=dev))


# ── episodes / output ──
os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, f"{args.name}.jsonl")
cfg_path = os.path.join(args.out_dir, f"{args.name}.config.json")
ep_seeds = ([int(x) for x in args.seed_list.split(",") if x.strip()] if args.seed_list
            else S.episode_seeds(args.split, args.n, args.offset))
done_seeds = set()
if os.path.exists(out_path):
    with open(out_path) as fh:
        for line in fh:
            try:
                done_seeds.add(json.loads(line)["seed"])
            except Exception:
                pass
pending = [s for s in ep_seeds if s not in done_seeds]
with open(cfg_path, "w") as fh:
    json.dump({**{k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
               "git": git_hash(), "S2_MAX": S2_MAX, "S2_NOLIFT_STEP": S2_NOLIFT_STEP,
               "PARK_OFFSET": PARK_OFFSET, "SIM_RESET": SIM_RESET, "TRACE": TRACE, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
print(f"[runner] {args.name}: mode={args.mode} schedule={args.schedule} n={args.n} pending={len(pending)} "
      f"delay={args.delay} s2_grip={args.s2_grip} rule={args.s2_rule} out={out_path}")
out_fh = open(out_path, "a")
ep_attempts_log: dict[int, list] = {}


def write_episode(rec: dict) -> None:
    out_fh.write(json.dumps(rec) + "\n")
    out_fh.flush()


def start_s2(ids: list[int]) -> None:
    if not ids:
        return
    inits, dps = [], []
    for i in ids:
        sd, a = slot_ep[i], slot_attempt[i]
        inits.append(S.draw_s2_init(sd, a, dist_min=args.obj_dist_min, dist_max=args.obj_dist_max,
                                    heading_std=args.heading_std, heading_clip=args.heading_clip))
        dps.append(S.dp_seed(sd, a, S.STREAM_S2_DP))
    seeded_s2_reset(ids, inits)
    idt = torch.tensor(ids, dtype=torch.long, device=dev)
    s2_dp.reset_envs(idt, dps)
    phase[idt] = S2
    s2_t[idt] = 0; s2_cnt[idt] = 0; s2_first_hold[idt] = -1
    s2_maxrun[idt] = 0; s2_grun[idt] = 0; s2_maxgrun[idt] = 0
    s2_minz[idt] = 9.0; s2_maxz[idt] = 0.0
    for i in ids:
        s2_status[i] = None
        s2_success_t[i] = -1
    if args.dump_steps and 0 in ids:
        dump_cur.clear()


cam_state = {"ph": -1, "since": 0, "js_done": False}


def start_s4(ids: list[int]) -> None:
    if not ids:
        return
    cam_state.update({"ph": -1, "since": 0, "js_done": False})
    idt = torch.tensor(ids, dtype=torch.long, device=dev)
    jp = env.robot.data.joint_pos
    init_pose6[idt] = torch.cat([jp[idt][:, ARM5], jp[idt][:, GRIP:GRIP + 1]], dim=-1)
    seeded_dest_respawn(ids, [S.draw_s4_init(slot_ep[i], slot_attempt[i]) for i in ids])
    s4_dp.reset_envs(idt, [S.dp_seed(slot_ep[i], slot_attempt[i], S.STREAM_S4_DP) for i in ids])
    s4_state_reset(idt)
    if args.s4_policy == "expert":
        expert.reset(idt, [S.dp_seed(slot_ep[i], slot_attempt[i], S.STREAM_S4_DP) + 17 for i in ids])
    for i in ids:
        demo_buf[i] = []
    phase[idt] = S4


def s4_bcresip_action(s4_obs: torch.Tensor, s4_mask: torch.Tensor, src_h: torch.Tensor, base_dst: torch.Tensor) -> torch.Tensor:
    """get_s3_action (eval_s3.py:300-349): frozen 55D BC + v25 ResiP with phase-dependent residual scales."""
    base = torch.nan_to_num(s4_dp.act_normalized(s4_obs, s4_mask), nan=0.0)
    nobs = torch.nan_to_num(s4_dp.normalizer(s4_obs, "obs", forward=True).clamp(-3, 3), nan=0.0)
    if s4_res is None:   # BC only (e.g. a retrained BC without a matching residual); same phase-D base zeroing
        a4 = s4_dp.normalizer(base, "action", forward=False)
        a4[st["obs_d"], 6:9] = 0.0
        return a4.clamp(-1, 1)
    _, _, _, _, ra = s4_res.get_action_and_value(torch.cat([nobs, base], dim=-1))
    ra = torch.clamp(ra, -1.0, 1.0)
    is_a = st["phase_a_active"]
    is_d = st["obs_d"]
    is_c = st["obs_c"] & (~is_d)
    is_b = (~is_a) & (~is_c) & (~is_d)
    sc = torch.zeros(N, AD, device=dev)
    sc[is_a] = sc_a; sc[is_b] = sc_b; sc[is_c] = sc_c; sc[is_d] = sc_d
    ok = is_b & (src_h < 0.06) & (upright_all() > 0.90) & (base_dst < 0.40)
    sc[ok, 5] = 0.50
    nact = base + ra * sc
    nact[:, 5] = torch.clamp(nact[:, 5], -1.0, 1.0)
    a4 = s4_dp.normalizer(nact, "action", forward=False)
    a4[is_d, 6:9] = 0.0
    return a4.clamp(-1, 1)


def assign_new(ids: list[int]) -> list[int]:
    got = []
    for i in ids:
        if pending:
            slot_ep[i] = pending.pop(0)
            slot_attempt[i] = 0
            ep_attempts_log[slot_ep[i]] = []
            got.append(i)
        else:
            slot_ep[i] = -1
            phase[i] = IDLE
    return got


def s2_attempt_record(i: int) -> dict:
    return {"attempt": slot_attempt[i], "s2_status": s2_status[i], "s2_steps": int(s2_t[i]),
            "first_hold": int(s2_first_hold[i]), "success_t": s2_success_t[i],
            "min_objz": round(float(s2_minz[i]), 4), "max_objz": round(float(s2_maxz[i]), 4),
            "max_hold_run": int(s2_maxrun[i]), "max_grasp_run": int(s2_maxgrun[i])}


def finish_s2only(i: int) -> None:
    rec = {"seed": slot_ep[i], "mode": "s2only", **s2_attempt_record(i), "success": s2_status[i] == "success"}
    write_episode(rec)
    save_trace(i, slot_ep[i])
    if args.dump_steps and i == 0:
        dumps.append({"seed": slot_ep[i], "rows": torch.stack(dump_cur) if dump_cur else None})
        torch.save(dumps, os.path.join(args.out_dir, f"{args.name}_dump.pt"))


def start_carry(ids: list[int]) -> None:
    idt = torch.tensor(ids, dtype=torch.long, device=dev)
    jp = env.robot.data.joint_pos
    c_init6[idt] = torch.cat([jp[idt][:, ARM5], jp[idt][:, GRIP:GRIP + 1]], dim=-1)
    for i in ids:
        g = np.random.RandomState((slot_ep[i] * 1009 + slot_attempt[i] * 7 + 3) % (2 ** 31))
        c_order[i] = torch.tensor(g.permutation(6), device=dev)
    if args.carry_policy == "bcresip":
        c_dp.reset_envs(idt, [S.dp_seed(slot_ep[i], slot_attempt[i], S.STREAM_S4_DP) for i in ids])
    if args.carry_policy == "hold":
        c_exp.reset(idt)
    c_k[idt] = 0; c_done[idt] = False; c_drop[idt] = -1; c_loss[idt] = -1; c_fell[idt] = -1
    c_lin[idt] = 0; c_ang[idt] = 0; c_cnt[idt] = 0; c_minz[idt] = 9.0; c_maxtilt[idt] = 0.0
    c_griperr[idt] = 0.0; c_armerr[idt] = 0.0
    for i in ids:
        demo_buf[i] = []
    phase[idt] = CARRY


def finish_carry(i: int) -> None:
    status = "drop" if c_drop[i] >= 0 else ("fell" if c_fell[i] >= 0 else "carry_ok")
    cnt = c_cnt[i].clamp(min=1)
    d_at = -1
    if c_drop[i] >= 0:
        d_at = int(c_order[i, min(int(c_drop[i]) // args.carry_seg_steps, 5)])
    rec = {"seed": slot_ep[i], "mode": "s2carry", "status": status, "success": status == "carry_ok",
           "carry_policy": args.carry_policy, "attempts": slot_attempt[i] + 1,
           "s2_attempts": ep_attempts_log.get(slot_ep[i], []), "carry_steps": int(c_k[i]),
           "drop_step": int(c_drop[i]), "drop_dir": DIR_NAMES[d_at] if d_at >= 0 else None,
           "hold_loss_step": int(c_loss[i]), "fell_step": int(c_fell[i]),
           "order": [DIR_NAMES[j] for j in c_order[i].tolist()],
           "lin_err": {DIR_NAMES[j]: round(float(c_lin[i, j] / cnt[j]), 4) for j in range(6) if c_cnt[i, j] > 0},
           "ang_err": {DIR_NAMES[j]: round(float(c_ang[i, j] / cnt[j]), 4) for j in range(6) if c_cnt[i, j] > 0},
           "min_objz": round(float(c_minz[i]), 4), "max_obj_tilt": round(float(c_maxtilt[i]), 4),
           "mean_arm_err": round(float(c_armerr[i] / max(int(c_k[i]), 1)), 4),
           "mean_grip_err": round(float(c_griperr[i] / max(int(c_k[i]), 1)), 4),
           "init6": [round(v, 4) for v in c_init6[i].tolist()], "env_reset": bool(auto_reset[i])}
    write_episode(rec)
    if args.record_demos and status == "carry_ok" and demo_buf[i]:
        import h5py
        with h5py.File(args.record_demos, "a") as hf:
            g = hf.create_group(f"episode_{slot_ep[i]}_{slot_attempt[i]}")
            g.create_dataset("obs", data=torch.stack([o for o, _ in demo_buf[i]]).numpy())
            g.create_dataset("actions", data=torch.stack([a for _, a in demo_buf[i]]).numpy())
            g.attrs["seed"] = slot_ep[i]
            g.attrs["order"] = ",".join(DIR_NAMES[j] for j in c_order[i].tolist())
    demo_buf[i] = []
    save_trace(i, slot_ep[i])


def s4_status(i: int) -> str:
    if st["toppled"][i]:
        return "place_then_topple"
    if st["rest_reached"][i]:
        return "place_rest"
    if st["open_conf"][i]:
        return "place_open"
    if st["placed"][i]:
        return "place"
    if st["dropped"][i]:
        return "drop"
    return "timeout"


def finish_s2s4(i: int) -> None:
    status = s4_status(i)
    if CAMS is not None:
        placed_gt = status in ("place", "place_open", "place_rest") and float(upright_all()[i]) >= 0.7
        save_s4_images(i, "J3s4" if status == "drop" else "J4",
                       {"status": status, "gt": ("standing" if float(upright_all()[i]) >= 0.7 else "toppled")
                        if status == "drop" else ("placed" if placed_gt else "not_placed")})
    rec = {"seed": slot_ep[i], "mode": "s2s4", "status": status,
           "success": status == "place_rest",
           "placed_ok": status in ("place", "place_open", "place_rest"),
           "attempts": slot_attempt[i] + 1, "s2_attempts": ep_attempts_log.get(slot_ep[i], []),
           "s4_steps": int(st["finish"][i]) if st["finish"][i] >= 0 else int(s4_k[i]),
           "place_step": int(st["place_step"][i]), "open_step": int(st["open_step"][i]),
           "rest_step": int(st["rest_step"][i]), "phase_a_steps": int(st["phase_a_steps"][i]),
           "phb_start": int(st["phb_start"][i]),
           "arm1_delta_b": (None if torch.isnan(st["arm1_b"][i]) else round(float(st["arm1_max_b"][i] - st["arm1_b"][i]), 3)),
           "min_src_dst": round(float(st["min_src"][i]), 4), "max_grip": round(float(st["max_grip"][i]), 4),
           "min_objz": round(float(st["min_objz"][i]), 4), "env_reset": bool(auto_reset[i])}
    write_episode(rec)
    if args.record_demos and status == "place_rest" and demo_buf[i]:
        import h5py
        with h5py.File(args.record_demos, "a") as hf:
            g = hf.create_group(f"episode_{slot_ep[i]}_{slot_attempt[i]}")
            g.create_dataset("obs", data=torch.stack([o for o, _ in demo_buf[i]]).numpy())
            g.create_dataset("actions", data=torch.stack([a for _, a in demo_buf[i]]).numpy())
            g.attrs["seed"] = slot_ep[i]
    demo_buf[i] = []
    save_trace(i, slot_ep[i])


# ── main loop ──
t0 = time.time()
gstep = 0
first = assign_new(list(range(N)))
obs, _ = env.reset()
start_s2(first)
obs = fresh_obs()
rounds_s2_phase = True  # rounds schedule: True while the round's S2 stage runs
n_done = len(done_seeds)

while (phase != IDLE).any():
    obs30 = obs
    action = torch.zeros(N, 9, device=dev)
    s2_mask = (phase == S2) | (phase == S2_WAIT)
    s4_mask = (phase == S4) if args.mode == "s2s4" else torch.zeros(N, dtype=torch.bool, device=dev)

    # ---------- S4 pre-step (eval_s3.py:653-735) ----------
    if args.mode == "s2s4" and s4_mask.any():
        kk = s4_k
        base_dst = torch.norm(env.robot.data.root_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)
        to_b = s4_mask & st["phase_a_active"] & (base_dst <= S3_PHASE_B_DIST)
        if to_b.any():
            jp_now = env.robot.data.joint_pos
            st["arm1_b"][to_b] = jp_now[to_b, env.arm_idx[1]]
            st["objz_b"][to_b] = objz_all()[to_b]
            st["phb_start"][to_b] = kk[to_b]
            st["phase_a_active"][to_b] = False
        arm1_pre = env.robot.data.joint_pos[:, env.arm_idx[1]]
        grip_pre = env.robot.data.joint_pos[:, GRIP]
        holding_pre = contact_all() > float(env.cfg.grasp_contact_threshold)
        rising = arm1_pre > (init_pose6[:, 1] + 0.10)
        st["rise_ct"][rising & st["obs_a"]] += 1
        st["rise_ct"][~rising] = 0
        near_b = base_dst <= 0.40
        nm = st["obs_a"] & (base_dst < 0.45)
        st["near_ct"][nm] += 1
        st["near_ct"][~nm] = 0
        st["obs_a"][((st["rise_ct"] >= 5) & near_b) | (st["near_ct"] >= 300)] = False
        in_b = (~st["obs_a"]) & (~st["obs_c"])
        src_h = objz_all()
        sdxy = torch.norm(env.object_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)
        lowered = in_b & holding_pre & (grip_pre < float(env.cfg.grasp_gripper_threshold)) & (src_h < 0.058) & (sdxy < 0.25)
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
        if args.s4_policy == "expert":
            a4 = expert.act(s4_mask & ~st["s4_done"], holding_pre)
        else:
            a4 = s4_bcresip_action(s4_obs, s4_mask, src_h, base_dst)
        act4 = s4_mask & ~st["s4_done"]  # eval_s3: action[done] = 0
        action[act4] = a4[act4]
        if args.record_demos:
            # label = the expert's own action (differs from the executed one only during v4c pauses)
            lab = expert.last_label if args.s4_policy == "expert" else a4
            o4, a4c = s4_obs.detach().cpu(), lab.detach().cpu()
            for i in act4.nonzero(as_tuple=False).flatten().tolist():
                demo_buf[i].append((o4[i], a4c[i]))

    if args.mode == "s2carry" and (phase == CARRY).any():
        cm = phase == CARRY
        di = c_dir_idx()
        if args.carry_policy == "bcresip":
            o39 = torch.cat([obs30, DIR_CMD[di], c_init6], dim=-1)
            base = torch.nan_to_num(c_dp.act_normalized(o39, cm), nan=0.0)
            nobs = torch.nan_to_num(c_dp.normalizer(o39, "obs", forward=True).clamp(-3, 3), nan=0.0)
            if c_res is None:
                ac = c_dp.normalizer(base, "action", forward=False).clamp(-1, 1)
            else:
                _, _, _, _, ra = c_res.get_action_and_value(torch.cat([nobs, base], dim=-1))
                ac = c_dp.normalizer(base + ra.clamp(-1, 1) * c_scale, "action", forward=False).clamp(-1, 1)
        elif args.carry_policy == "script":
            ac = torch.zeros(N, 9, device=dev)
            lim = env._arm_action_limits_override if env._arm_action_limits_override is not None \
                else env.robot.data.soft_joint_pos_limits[:, list(env.arm_idx[:6])]
            lo, hi = lim[..., 0], lim[..., 1]
            fin = torch.isfinite(lo) & torch.isfinite(hi) & ((hi - lo) > 1e-6)
            cen = torch.where(fin, 0.5 * (lo + hi), torch.zeros_like(lo)); hal = torch.where(fin, 0.5 * (hi - lo), torch.ones_like(lo))
            ac[:, :6] = ((c_init6 - cen) / hal).clamp(-1, 1)
            ac[:, 6:9] = DIR_ACT[di]
        else:
            ac = c_exp.act(cm, c_init6, DIR_ACT[di], c_k % args.carry_seg_steps)
        action[cm] = ac[cm]
        if args.record_demos:   # carry BC obs (39D = 30D + dir_cmd + init_arm_pose6, as eval_vlm_rl/collect_carry)
            o39r = torch.cat([obs30, DIR_CMD[di], c_init6], dim=-1).detach().cpu()
            acr = ac.detach().cpu()
            for i in cm.nonzero(as_tuple=False).flatten().tolist():
                demo_buf[i].append((o39r[i], acr[i]))
    if s2_mask.any():
        a2 = s2_action(obs30, s2_mask)
        action[s2_mask] = a2[s2_mask]
    if args.dump_steps and phase[0] == S2 and int(s2_t[0]) < args.dump_steps:
        rd = env.robot.data
        dump_cur.append(torch.cat([obs30[0], action[0], rd.joint_pos[0], rd.joint_vel[0], rd.root_pos_w[0],
                                   rd.root_quat_w[0], rd.root_lin_vel_w[0], env.object_pos_w[0]]).float().cpu())

    obs_d, _, ter, tru, _ = env.step(action)
    obs = obs_d["policy"] if isinstance(obs_d, dict) else obs_d
    gstep += 1
    auto_reset = (ter | tru).view(-1).bool()

    grip = env.robot.data.joint_pos[:, GRIP]
    cf = contact_all()
    has_contact = cf > float(env.cfg.grasp_contact_threshold)
    objz = objz_all()

    # ---------- S2 post-step (eval_s3.py:521-534 + nominal rule) ----------
    m2 = phase == S2
    if m2.any():
        s2_t[m2] += 1
        s2_minz[m2] = torch.minimum(s2_minz[m2], objz[m2])
        s2_maxz[m2] = torch.maximum(s2_maxz[m2], objz[m2])
        good = m2 & (grip < float(env.cfg.grasp_gripper_threshold)) & has_contact & (objz > 0.05)
        s2_cnt[:] = torch.where(good, s2_cnt + 1, torch.where(m2, torch.zeros_like(s2_cnt), s2_cnt))
        s2_maxrun[:] = torch.maximum(s2_maxrun, s2_cnt)
        gg = m2 & env.object_grasped.view(-1).bool() & (objz > 0.05)
        s2_grun[:] = torch.where(gg, s2_grun + 1, torch.where(m2, torch.zeros_like(s2_grun), s2_grun))
        s2_maxgrun[:] = torch.maximum(s2_maxgrun, s2_grun)
        newhold = good & (s2_first_hold < 0)
        s2_first_hold[newhold] = s2_t[newhold]
        lifted = m2 & (s2_cnt >= args.s2_lift_hold)
        topple = m2 & ~lifted & ((s2_t - 1) > 20) & (objz < 0.026)
        nolift = torch.zeros_like(m2)
        if S2_NOLIFT_STEP is not None:
            nolift = m2 & ~lifted & ~topple & (s2_t == S2_NOLIFT_STEP) & (objz < 0.04)
        tout = m2 & ~lifted & ~topple & ~nolift & (s2_t >= S2_MAX)
        er = m2 & auto_reset & ~lifted
        for name, msk in (("success", lifted), ("topple", topple), ("nolift", nolift), ("timeout", tout), ("env_reset", er)):
            for i in msk.nonzero(as_tuple=False).flatten().tolist():
                if s2_status[i] is None:
                    s2_status[i] = name
                    if name == "success":
                        s2_success_t[i] = int(s2_t[i])

    # ---------- S4 post-step (eval_s3.py:724-843) ----------
    if args.mode == "s2s4" and s4_mask.any():
        active = s4_mask & ~st["s4_done"]
        kk = s4_k
        src_dst = torch.norm(env.object_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)
        upr = upright_all()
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
        rc = (st["placed"] & st["open_conf"] & retract_latch & (~has_contact) & (arm_rest_err < S3_REST_ARM_ERR)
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
        if CAMS is not None:
            phi = 3 if bool(st["obs_d"][0]) else 2 if bool(st["obs_c"][0]) else 0 if bool(st["obs_a"][0]) else 1
            if phi != cam_state["ph"] or int(s4_k[0]) == 0:
                cam_state["ph"], cam_state["since"] = phi, int(s4_k[0])
            held0 = bool(has_contact[0]) and float(grip[0]) < 0.65
            if (not cam_state["js_done"]) and int(s4_k[0]) - cam_state["since"] >= 600 and held0 and bool(active[0]):
                cam_state["js_done"] = True
                save_s4_images(0, "Js", {"gt": "stall", "phase": phi})
        s4_k[s4_mask] += 1

    # ---------- carry post-step ----------
    if args.mode == "s2carry" and (phase == CARRY).any():
        cm = phase == CARRY
        di = c_dir_idx()
        rd = env.robot.data
        tv = DIR_ACT[di]
        tvx, tvy, twz = tv[:, 0] * float(env.cfg.max_lin_vel), tv[:, 1] * float(env.cfg.max_lin_vel), tv[:, 2] * float(env.cfg.max_ang_vel)
        lin_e = torch.sqrt((rd.root_lin_vel_b[:, 0] - tvx) ** 2 + (rd.root_lin_vel_b[:, 1] - tvy) ** 2)
        ang_e = (rd.root_ang_vel_b[:, 2] - twz).abs()
        oh = torch.nn.functional.one_hot(di, 6).float() * cm.float().unsqueeze(1)
        c_lin += oh * lin_e.unsqueeze(1); c_ang += oh * ang_e.unsqueeze(1); c_cnt += oh
        c_minz[cm] = torch.minimum(c_minz[cm], objz[cm])
        tilt = torch.acos(upright_all().clamp(-1, 1))
        c_maxtilt[cm] = torch.maximum(c_maxtilt[cm], tilt[cm])
        c_armerr[cm] += torch.norm(rd.joint_pos[:, ARM5] - c_init6[:, :5], dim=-1)[cm]
        c_griperr[cm] += (grip - c_init6[:, 5]).abs()[cm]
        good_c = (grip < float(env.cfg.grasp_gripper_threshold)) & has_contact & (objz > 0.05)
        nl = cm & ~good_c & (c_loss < 0) & (c_k > 0)
        c_loss[nl] = c_k[nl]
        rup = quat_apply(rd.root_quat_w, torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(N, -1))[:, 2]
        nf = cm & (rup < 0.8) & (c_fell < 0)
        c_fell[nf] = c_k[nf]
        nd = cm & (objz < 0.03) & (c_k > 10) & (c_drop < 0)
        c_drop[nd] = c_k[nd]
        c_k[cm] += 1
        c_done |= cm & ((c_drop >= 0) | (c_fell >= 0) | (c_k >= C_TOTAL))

    # ---------- per-step trace (paper §6 failure taxonomy, Phase 2 calibration) ----------
    if TRACE:
        rd = env.robot.data
        org = env.scene.env_origins
        jaw = env._fixed_jaw_body_idx
        if jaw >= 0:
            ee = rd.body_pos_w[:, jaw] + quat_apply(rd.body_quat_w[:, jaw], env._ee_local_offset.expand(N, -1))
            eed = torch.norm(ee - env.object_pos_w, dim=-1)
        else:
            ee = rd.root_pos_w.clone()
            eed = torch.full((N,), -1.0, device=dev)
        up_w = quat_apply(env.object_rigid.data.root_quat_w, torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(N, -1))
        up_b = quat_apply_inverse(rd.root_quat_w, up_w)
        ee_b = quat_apply_inverse(rd.root_quat_w, ee - rd.root_pos_w)
        cup_b = quat_apply_inverse(rd.root_quat_w, env.dest_object_pos_w - rd.root_pos_w)[:, :2]
        obj_b = quat_apply_inverse(rd.root_quat_w, env.object_pos_w - rd.root_pos_w)[:, :2]
        q = rd.root_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        goodf = (grip < float(env.cfg.grasp_gripper_threshold)) & has_contact & (objz > 0.05)
        kcol = s2_t.float()
        if args.mode == "s2carry":
            kcol = torch.where(phase == CARRY, c_k.float(), kcol)
        if args.mode == "s2s4":
            kcol = torch.where(phase == S4, s4_k.float(), kcol)
            s4f = torch.stack([st["obs_a"].float(), st["obs_c"].float(), st["obs_d"].float(),
                               torch.norm(env.object_pos_w[:, :2] - env.dest_object_pos_w[:, :2], dim=-1)], dim=1)
        else:
            s4f = torch.zeros(N, 4, device=dev)
        att = torch.tensor(slot_attempt, dtype=torch.float32, device=dev)
        row = torch.cat([phase.float()[:, None], att[:, None], kcol[:, None], grip[:, None], rd.joint_pos_target[:, GRIP:GRIP + 1],
                         rd.joint_pos[:, ARM5], rd.joint_pos_target[:, ARM5], cf[:, None], goodf.float()[:, None], objz[:, None],
                         upright_all()[:, None], env.object_pos_w[:, :2] - org[:, :2], eed[:, None], rd.root_pos_w[:, :2] - org[:, :2],
                         yaw[:, None], rd.root_lin_vel_b[:, :2], rd.root_ang_vel_b[:, 2:3], action,
                         env.object_grasped.view(-1, 1).float(), s4f, up_b, ee_b, cup_b, obj_b], dim=1).float().cpu()
        for i in ((phase == S2) | (phase == S2_WAIT) | (phase == S4) | (phase == CARRY)).nonzero(as_tuple=False).flatten().tolist():
            trace_rows[i].append(row[i])

    # ---------- transitions ----------
    if args.schedule == "async":
        restart, finished = [], []
        for i in (phase == S2).nonzero(as_tuple=False).flatten().tolist():
            stt = s2_status[i]
            if stt is None:
                continue
            if args.mode == "s2only":
                finish_s2only(i)
                finished.append(i)
            else:
                ep_attempts_log[slot_ep[i]].append(s2_attempt_record(i))
                if stt == "success":
                    start_carry([i]) if args.mode == "s2carry" else start_s4([i])
                elif slot_attempt[i] + 1 >= args.max_attempts:
                    write_episode({"seed": slot_ep[i], "mode": args.mode, "status": "s2_exhausted", "success": False,
                                   "placed_ok": False, "attempts": slot_attempt[i] + 1,
                                   "s2_attempts": ep_attempts_log[slot_ep[i]]})
                    save_trace(i, slot_ep[i])
                    finished.append(i)
                else:
                    slot_attempt[i] += 1
                    restart.append(i)
        if args.mode == "s2carry":
            endc = (phase == CARRY) & (c_done | auto_reset)
            for i in endc.nonzero(as_tuple=False).flatten().tolist():
                finish_carry(i)
                finished.append(i)
        if args.mode == "s2s4":
            m4 = (phase == S4)
            # --s4_post_done K: after a drop / topple end event keep stepping K steps (action 0, as eval_s3's
            # action[done] = 0) so the trace records the settled object state (Exp 2a failure state / J3 point)
            done_end = st["s4_done"] & ((s4_k - st["finish"]) >= args.s4_post_done)
            end4 = m4 & (done_end | (s4_k >= args.s4_max) | auto_reset)
            if args.s4_stop_on_rest > 0:
                end4 |= m4 & st["rest_reached"] & ((s4_k - st["rest_step"]) >= args.s4_stop_on_rest)
            for i in end4.nonzero(as_tuple=False).flatten().tolist():
                finish_s2s4(i)
                finished.append(i)
        newly = assign_new(finished)
        start_s2(restart + newly)
        if restart or newly:
            obs = fresh_obs()
        n_done += len(finished)
    else:  # rounds (eval_s3 semantics)
        if rounds_s2_phase:
            for i in (phase == S2).nonzero(as_tuple=False).flatten().tolist():
                if s2_status[i] == "success":
                    phase[i] = S2_WAIT  # keeps running S2 policy (eval_s3 does not zero lifted envs)
                elif s2_status[i] is not None:
                    phase[i] = DONE_WAIT
            if not (phase == S2).any():
                rounds_s2_phase = False
                lifted_ids = (phase == S2_WAIT).nonzero(as_tuple=False).flatten().tolist()
                if args.mode == "s2only":
                    for i in (phase != IDLE).nonzero(as_tuple=False).flatten().tolist():
                        finish_s2only(i)
                        n_done += 1
                    phase[phase != IDLE] = DONE_WAIT
                else:
                    for i in (phase != IDLE).nonzero(as_tuple=False).flatten().tolist():
                        ep_attempts_log[slot_ep[i]].append(s2_attempt_record(i))
                    start_s4(lifted_ids)
        if not rounds_s2_phase:
            if args.mode == "s2s4":
                m4 = (phase == S4)
                end4 = m4 & (st["s4_done"] | (s4_k >= args.s4_max))
                if m4.any() and not (m4 & ~end4).any():
                    for i in end4.nonzero(as_tuple=False).flatten().tolist():
                        finish_s2s4(i)
                        n_done += 1
                        phase[i] = DONE_WAIT
                        slot_ep[i] = -2  # finished marker
                elif not m4.any():
                    pass
            if not (phase == S4).any():
                # round end: failed S2 slots retry with next attempt; finished slots take new episodes
                retry, fresh = [], []
                for i in range(N):
                    if phase[i] != DONE_WAIT:
                        continue
                    if args.mode == "s2s4" and slot_ep[i] >= 0 and s2_status[i] != "success":
                        if slot_attempt[i] + 1 >= args.max_attempts:
                            write_episode({"seed": slot_ep[i], "mode": "s2s4", "status": "s2_exhausted",
                                           "success": False, "placed_ok": False, "attempts": slot_attempt[i] + 1,
                                           "s2_attempts": ep_attempts_log[slot_ep[i]]})
                            n_done += 1
                            fresh.append(i)
                        else:
                            slot_attempt[i] += 1
                            retry.append(i)
                    else:
                        fresh.append(i)
                newly = assign_new(fresh)
                start_s2(retry + newly)
                if retry or newly:
                    obs = fresh_obs()
                    rounds_s2_phase = True

    if gstep % 200 == 0:
        el = time.time() - t0
        print(f"[runner] step={gstep} done={n_done}/{args.n} S2={int((phase == S2).sum())} "
              f"S2w={int((phase == S2_WAIT).sum())} S4={int((phase == S4).sum())} C={int((phase == CARRY).sum())} "
              f"{gstep / max(el, 1e-6):.1f} steps/s ({gstep * N / max(el, 1e-6):.0f} env-steps/s)")

el = time.time() - t0
out_fh.close()
if sim_reset_secs:
    print(f"[runner] sim.reset: n={len(sim_reset_secs)} mean={sum(sim_reset_secs)/len(sim_reset_secs):.2f}s max={max(sim_reset_secs):.2f}s")
print(f"[runner] FINISHED {args.name}: {gstep} steps in {el:.0f}s ({gstep / max(el, 1e-6):.1f} steps/s, num_envs={N})")
with open(cfg_path) as fh:
    c = json.load(fh)
c.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(el, 1), "global_steps": gstep,
          "steps_per_s": round(gstep / max(el, 1e-6), 2)})
with open(cfg_path, "w") as fh:
    json.dump(c, fh, indent=1)
sys.stdout.flush()
os._exit(0)  # Isaac Sim app.close() hangs (known); results are already flushed
