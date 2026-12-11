#!/usr/bin/env python3
"""Exp 1 / 1b runner (paper.md §5-§8): S2 alone with failure detection + recovery, num_envs = 1, sequential.

One episode = one seed, a fixed total step budget (same for every arm, paper §5):
  judge none : the S2 policy runs for the whole budget (it may retry on its own); success = GT hold 200.
  judge X    : J1 at the S2 end trigger (non-GT: gripper measured closed + arm static near the lift pose for
               N steps, or the attempt limit), Jd every k steps while lifting, J3 right after a failure,
               then the recovery rule table of §7 (restart / backtrack / select), until success, termination
               or the end of the budget.
Success (primary metric) = GT eval_s3 good_hold for 200 consecutive steps within the budget, for every arm.

Per-env DP state, seeded inits and sim.reset per episode come from runner.py (STATUS decisions 7, 15);
num_envs = 1 follows the user's eval rule (decision 12), so the vectorized structure of paper §9 is not needed.

Usage: thesis/scripts/run_isaac601.sh thesis/src/rec_runner.py --headless --name e1_c0_gt --judge gt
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
# condition (paper §8)
p.add_argument("--cond", default="C0", help="label only; the knobs below define the condition")
p.add_argument("--delay", type=int, default=1)
p.add_argument("--s2_grip", type=float, default=0.30)
p.add_argument("--obj_dist_min", type=float, default=0.8)
p.add_argument("--obj_dist_max", type=float, default=1.2)
p.add_argument("--heading_std", type=float, default=0.3)
p.add_argument("--heading_clip", type=float, default=0.5)
p.add_argument("--obs_noise", type=float, default=0.0, help="C2: sigma (m) on the policy's object-relative position")
p.add_argument("--occl_dist", type=float, default=0.0, help="C2: freeze the object-relative obs when EE-object < this")
p.add_argument("--arm_noise", type=float, default=0.0, help="C3: sigma on the normalized arm actions")
# judge / recovery (paper §6-§7)
p.add_argument("--judge", choices=["none", "gt", "noisy", "exec", "vlm", "fusion"], default="none")
p.add_argument("--vlm_url", default="http://localhost:8000")
p.add_argument("--vlm_model", default="Qwen/Qwen3-VL-8B-Instruct")
p.add_argument("--vlm_autostart", type=int, default=1,
               help="judge vlm/fusion: if --vlm_url is not answering, start thesis/scripts/local_vlm_server.py (VLM venv) "
                    "as a child process for this run and stop it at the end")
p.add_argument("--prompt_dir", default=os.path.join(REPO, "thesis", "prompts", "v1"))
p.add_argument("--noisy_p", type=float, default=0.1)
p.add_argument("--noisy_mode", choices=["sym", "fa", "miss"], default="sym")
p.add_argument("--exec_thr", default=os.path.join(REPO, "thesis", "configs", "exec_thr.json"))
p.add_argument("--trigger", default=os.path.join(REPO, "thesis", "configs", "j1_trigger.json"))
p.add_argument("--action", choices=["restart", "backtrack", "select"], default="restart")
p.add_argument("--bt_k", type=int, default=60, help="backtrack: steps replayed in reverse")
p.add_argument("--sel_r", type=float, default=0.25, help="select: gripper-object distance threshold (m)")
p.add_argument("--att_limit", type=int, default=1400, help="S2 attempt limit (2 x training 700, user rule)")
p.add_argument("--budget", type=int, default=4200, help="total steps per episode (= 3 attempts), all arms")
p.add_argument("--jd_every", type=int, default=10)
p.add_argument("--rec_max", type=int, default=600, help="max steps of one scripted restart")
p.add_argument("--none_stop_topple", type=int, default=1,
               help="judge none: stop the episode once the object has lain toppled for 100 steps (outcome fixed; "
                    "computational shortcut, checked in STATUS decision 22)")
# policy / env
p.add_argument("--s2_bc", default="checkpoints/dp_bc_small/dp_bc_epoch150.pt")
p.add_argument("--s2_resip", default="backup/appoachandlift/resip64%.pt")
p.add_argument("--inference_steps", type=int, default=4)
p.add_argument("--grasp_max_object_dist", type=float, default=0.50)
p.add_argument("--object_usd", default=f"{OBJ_DIR}/5_HTP/model_clean.usd")
p.add_argument("--dest_object_usd", default=f"{OBJ_DIR}/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd")
p.add_argument("--gripper_contact_prim_path", default="/World/envs/env_.*/Robot/Moving_Jaw_08d_v1")
p.add_argument("--out_dir", default=os.path.join(REPO, "thesis", "results"))
p.add_argument("--trace", type=int, default=1)
p.add_argument("--cams", type=int, default=0,
               help="1: render robot cameras at judgment events and save PNGs + labels (needs --enable_cameras)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_inverse  # noqa: E402

from lekiwi_skill2_eval import Skill2Env, Skill2EnvCfg  # noqa: E402
from per_env_dp import load_dp, load_resip  # noqa: E402
import seeds as S  # noqa: E402
from judges import make_judge, UP_THR  # noqa: E402

PARK_OFFSET = (30.0, 0.0)
HOLD_N = 200
JD_GRACE = 30         # Jd starts this many steps after the measured gripper closure (lets the grasp settle and lift)
JD_NOISE_CHECKS = 15  # NoisyGT: a window's false alarm falls on one of the first 15 checks (~150 steps)
STREAM_COND = 11      # C2/C3 noise
STREAM_REC = 12       # restart target heading draw
STREAM_JUDGE = 13

cfg = Skill2EnvCfg()
cfg.scene.num_envs = 1
cfg.sim.device = "cuda:0"   # the cfg default runs CPU PhysX, which is broken here (STATUS decision 15)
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
cfg.dest_object_mass = 50.0
cfg.grasp_success_height = 100.0
cfg.grasp_max_object_dist = args.grasp_max_object_dist
env = Skill2Env(cfg=cfg)
dev = env.device
ARM5 = env.arm_idx[:5]
GRIP = env.arm_idx[5]
GTHR = float(env.cfg.grasp_gripper_threshold)
CTHR = float(env.cfg.grasp_contact_threshold)
MAXV, MAXW = float(env.cfg.max_lin_vel), float(env.cfg.max_ang_vel)

s2_dp, s2_cfg = load_dp(args.s2_bc, dev, 1, args.inference_steps)
s2_res = load_resip(args.s2_resip, s2_cfg["obs_dim"], s2_cfg["act_dim"], dev)
s2_scale = torch.zeros(s2_cfg["act_dim"], device=dev)
s2_scale[0:5] = 0.20
s2_scale[5] = args.s2_grip
s2_scale[6:9] = 0.35
ACTIVE = torch.ones(1, dtype=torch.bool, device=dev)
CAMS = None
if args.cams or args.judge in ("vlm", "fusion"):
    from cams import RobotCams  # noqa: E402
    from PIL import Image  # noqa: E402
    CAMS = RobotCams(env)
    IMG_DIR = os.path.join(REPO, "thesis", "data", "images", args.name)
    os.makedirs(IMG_DIR, exist_ok=True)
    img_meta = open(os.path.join(IMG_DIR, "meta.jsonl"), "a")


VLM_PROC = None


def vlm_alive() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(args.vlm_url.rstrip("/") + "/health", timeout=2).read()
        return True
    except Exception:
        return False


def start_vlm_server() -> None:
    """Local Qwen3-VL server for this run (bf16, greedy; RESULTS.md §0). Dies with this process (PR_SET_PDEATHSIG)."""
    global VLM_PROC
    import ctypes
    import signal
    import subprocess
    port = args.vlm_url.rstrip("/").rsplit(":", 1)[-1]
    py = os.path.expanduser("~/.local/share/thesis-vlm-env/bin/python")
    log = os.path.join(REPO, "thesis", "logs", f"local_vlm_{args.name}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    def pdeath():
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    env_ = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_"))}
    VLM_PROC = subprocess.Popen([py, os.path.join(REPO, "thesis", "scripts", "local_vlm_server.py"), "--model",
                                 args.vlm_model, "--port", port], stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                preexec_fn=pdeath, env=env_)
    t0 = time.time()
    while not vlm_alive():
        if VLM_PROC.poll() is not None or time.time() - t0 > 900:
            raise RuntimeError(f"local VLM server did not come up (see {log})")
        time.sleep(3)
    print(f"[rec] local VLM server up in {time.time() - t0:.0f}s (pid {VLM_PROC.pid}, log {log})")


def stop_vlm_server() -> None:
    if VLM_PROC is not None and VLM_PROC.poll() is None:
        VLM_PROC.terminate()
        try:
            VLM_PROC.wait(timeout=30)
        except Exception:
            VLM_PROC.kill()


if args.judge in ("vlm", "fusion") and args.vlm_autostart and not vlm_alive():
    start_vlm_server()


def save_event_images(seed, ev, ims=None):
    """Save base/wrist PNGs with the event's GT label (Exp 3 / VLM dev set). `ims` = the images the judge already
    captured at this step (VLM / Fusion arms: the saved images are exactly what the VLM saw), else render now."""
    if not args.cams:
        return
    if not ims:
        ims = CAMS.capture()
    stem = f"{seed}_{ev['t']:05d}_{ev['pt']}"
    files = {}
    for k, im in ims.items():
        if im is not None:
            fn = f"{stem}_{k}.png"
            Image.fromarray(im).save(os.path.join(IMG_DIR, fn))
            files[k] = fn
    img_meta.write(json.dumps({"seed": seed, "run": args.name, **ev, "files": files}) + "\n")
    img_meta.flush()
TRIG = json.load(open(args.trigger)) if args.judge != "none" else {}
LIFT = torch.tensor(TRIG.get("lift_pose", [0.0] * 5), device=dev)
DEFAULT_Q6 = env.robot.data.default_joint_pos[0, list(env.arm_idx[:6])].clone()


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


def robot_yaw() -> float:
    q = env.robot.data.root_quat_w[0]
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]).item(), 1 - 2 * (q[2] ** 2 + q[3] ** 2).item())


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def seeded_s2_reset(init: dict) -> None:
    """runner.seeded_s2_reset for one env (sim.reset first, STATUS decision 15)."""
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
    ry = wrap(ang - math.pi / 2 + init["heading"])
    root[:, 3:7] = yaw_quat(torch.tensor([ry], device=dev))
    root[:, 7:] = 0.0
    env.robot.write_root_state_to_sim(root, idt)
    op = env.object_rigid.data.default_root_state[idt, :7].clone()
    op[:, :3] = obj
    op[:, 3:7] = yaw_quat(torch.tensor([init["obj_yaw"]], device=dev))
    env.object_rigid.write_root_pose_to_sim(op, env_ids=idt)
    env.object_rigid.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev), env_ids=idt)
    dr = env._dest_object_rigid
    if dr is not None:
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


def fresh_obs() -> torch.Tensor:
    env._cached_metrics = None
    o = env._get_observations()
    return o["policy"] if isinstance(o, dict) else o


def q_to_act(q6: torch.Tensor) -> torch.Tensor:
    """Exact inverse of Skill2Env._apply_action's arm mapping (as place_expert._q_to_act)."""
    if env._arm_action_limits_override is not None:
        lim = env._arm_action_limits_override[0]
    else:
        lim = env.robot.data.soft_joint_pos_limits[0, list(env.arm_idx[:6])]
    lo, hi = lim[..., 0], lim[..., 1]
    finite = torch.isfinite(lo) & torch.isfinite(hi) & ((hi - lo) > 1e-6)
    center = torch.where(finite, 0.5 * (lo + hi), torch.zeros_like(lo))
    half = torch.where(finite, 0.5 * (hi - lo), torch.ones_like(lo))
    return torch.where(finite, (q6 - center) / half, q6 / float(env.cfg.arm_action_scale)).clamp(-1.0, 1.0)


def ee_world() -> torch.Tensor:
    rd = env.robot.data
    jaw = env._fixed_jaw_body_idx
    return rd.body_pos_w[0, jaw] + quat_apply(rd.body_quat_w[0:1, jaw], env._ee_local_offset.view(1, 3))[0]


def upright() -> float:
    q = env.object_rigid.data.root_quat_w
    return float(quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=dev))[0, 2].clamp(0, 1))


def objz() -> float:
    return float(env.object_pos_w[0, 2] - env.scene.env_origins[0, 2])


def s2_policy_action(obs30: torch.Tensor) -> torch.Tensor:
    base = s2_dp.act_normalized(obs30, ACTIVE)
    nobs = torch.nan_to_num(s2_dp.normalizer(obs30, "obs", forward=True).clamp(-3, 3), nan=0.0)
    _, _, _, _, ra = s2_res.get_action_and_value(torch.cat([nobs, base], dim=-1))
    return s2_dp.normalizer(base + ra * s2_scale, "action", forward=False).clamp(-1, 1)


class Restart:
    """paper §7 S2 restart: open the gripper -> arm to the S2 reset pose (joint targets) while the base drives
    (velocity commands) to 1.0 m from the object, facing it with a seeded heading error |e| <= 0.3. No state is set
    directly; every step goes through env.step and counts against the budget. The base controller sees only the
    object position the policy sees (obs [21:24], body frame, C2 noise / occlusion included), no GT. Not arrived
    within --rec_max steps -> the recovery failed (episode status recovery_timeout)."""

    def __init__(self, seed, attempt):
        g = np.random.default_rng([int(seed), int(attempt), STREAM_REC])
        self.h_off = float(np.clip(g.normal(0.0, 0.3), -0.3, 0.3))
        self.k = 0
        self.q0 = env.robot.data.joint_pos[0, list(env.arm_idx[:6])].clone()
        self.v = torch.zeros(3, device=dev)

    def act(self, o):
        k = self.k
        self.k += 1
        a = torch.zeros(9, device=dev)
        q = self.q0.clone()
        # gripper: open (1.2 rad) while the arm leaves the object, then back to the reset pose value (0 = closed)
        # once the arm is at the reset pose and the base has backed away
        q[5] = 1.2 if k < 100 else 1.2 + (float(DEFAULT_Q6[5]) - 1.2) * min(1.0, (k - 100) / 30.0)
        if k >= 20:
            s = min(1.0, (k - 20) / 80.0)
            s = s * s * (3 - 2 * s)
            q[:5] = self.q0[:5] + (DEFAULT_Q6[:5] - self.q0[:5]) * s
        a[:6] = q_to_act(q)
        # perceived object position in the body frame (+x right, +y forward) = the policy's obs [21:24]
        rx, ry = float(o[0, 21]), float(o[0, 22])
        dn = math.hypot(rx, ry)
        bearing = math.atan2(rx, ry)                 # > 0: object to the right
        # target = the point on the robot-object line 1.0 m from the object; face the object with offset h_off
        ex, ey = rx - rx / max(dn, 1e-6), ry - ry / max(dn, 1e-6)
        e_yaw = wrap(self.h_off - bearing)          # > 0: turn counter-clockwise
        done_pos = abs(ex) < 0.03 and abs(ey) < 0.03 and abs(e_yaw) < 0.05
        cmd = torch.zeros(3, device=dev)
        if k >= 20:
            cmd[0] = max(-0.2, min(0.2, 1.0 * ex))
            cmd[1] = max(-0.2, min(0.2, 1.0 * ey))
            # the wz command sign is opposite to the measured yaw rate (place_expert.py, expert_t2)
            cmd[2] = max(-0.6, min(0.6, -1.5 * e_yaw))
        lim = torch.tensor([0.004, 0.004, 0.02], device=dev)
        self.v = self.v + (cmd - self.v).clamp(-lim, lim)
        a[6] = self.v[0] / MAXV
        a[7] = self.v[1] / MAXV
        a[8] = self.v[2] / MAXW
        arrived = k >= 140 and done_pos
        finished = arrived or k >= args.rec_max
        return a, finished, {"h_off": self.h_off, "dist": dn, "e_yaw": e_yaw, "timeout": float(finished and not arrived)}


class Backtrack:
    """Backtrack-style reversal (paper §7): replay the last K measured arm+gripper positions in reverse as targets,
    and the recorded base commands reversed with flipped sign. The object is not restored."""

    def __init__(self, hist, K):
        self.q = [h[0] for h in hist][-K:][::-1]
        self.b = [h[1] for h in hist][-K:][::-1]
        self.k = 0

    def act(self, o=None):
        a = torch.zeros(9, device=dev)
        if self.k < len(self.q):
            a[:6] = q_to_act(self.q[self.k])
            a[6:9] = -self.b[self.k]
        self.k += 1
        return a, self.k >= len(self.q) + 1, {"len": len(self.q)}


# ── output ──
os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, f"{args.name}.jsonl")
cfg_path = os.path.join(args.out_dir, f"{args.name}.config.json")
ep_seeds = ([int(x) for x in args.seed_list.split(",") if x.strip()] if args.seed_list
            else S.episode_seeds(args.split, args.n, args.offset))
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        try:
            done.add(json.loads(line)["seed"])
        except Exception:
            pass
pending = [s for s in ep_seeds if s not in done]
json.dump({**{k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
           "git": git_hash(), "trigger_cfg": TRIG, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(cfg_path, "w"), indent=1)
TRACE_DIR = os.path.join(REPO, "thesis", "data", "traces", args.name)
if args.trace:
    os.makedirs(TRACE_DIR, exist_ok=True)
TRACE_COLS = (["t", "attempt", "mode", "grip", "grip_tgt"] + [f"arm{j}" for j in range(5)] + [f"arm{j}_tgt" for j in range(5)]
              + ["cf", "good", "objz", "upright", "obj_x", "obj_y", "base_x", "base_y", "yaw", "ee_obj"]
              + [f"act{j}" for j in range(9)] + ["rel_x", "rel_y", "rel_z", "trig_run"])
print(f"[rec] {args.name}: cond={args.cond} judge={args.judge} action={args.action} pending={len(pending)} budget={args.budget}")
out_fh = open(out_path, "a")
POLICY, REC = 0, 1

obs, _ = env.reset()
t_start = time.time()
tot_steps = 0
for n_ep, seed in enumerate(pending):
    judge = None
    if args.judge != "none":
        judge = make_judge(args.judge, p=args.noisy_p, mode=args.noisy_mode,
                           seed=S.dp_seed(seed, 0, STREAM_JUDGE), thr_path=args.exec_thr,
                           vlm_url=args.vlm_url, vlm_model=args.vlm_model, prompt_dir=args.prompt_dir)
    gcond = np.random.default_rng([int(seed), 0, STREAM_COND])
    attempt = 0
    seeded_s2_reset(S.draw_s2_init(seed, 0, dist_min=args.obj_dist_min, dist_max=args.obj_dist_max,
                                   heading_std=args.heading_std, heading_clip=args.heading_clip))
    s2_dp.reset_envs([0], [S.dp_seed(seed, 0, S.STREAM_S2_DP)])
    obs = fresh_obs()
    if os.environ.get("REC_DEBUG"):
        print("[dbg] after reset obj", env.object_rigid.data.root_pos_w[0].tolist(), "cache", env.object_pos_w[0].tolist(),
              "robot", env.robot.data.root_pos_w[0].tolist())
    obj0 = env.object_pos_w[0, :2].clone()
    mode, rec = POLICY, None
    t_att = 0
    good_run = 0
    max_good_run, hold15_t = 0, -1      # auxiliary metric: held >= 15 consecutive steps (training's SR definition)
    good_off = 0
    trig_run = 0
    win_k, jd_check, close_run, j1_done = 0, 0, 0, False
    att_closed, att_good, att_opened = False, False, False     # attempt-level history for the §6 failure type
    first_close_t = -1
    rel_last = obs[0, 21:24].clone()
    hist = collections.deque(maxlen=400)
    gq = collections.deque(maxlen=5)
    events, recs = [], []
    n_rec = 0
    status, success_t = None, -1
    topple_run = 0
    rows = []
    rec_info = None
    arm_prev = None
    for t in range(args.budget):
        # ---- observation conditioning (C2) ----
        o = obs.clone()
        if args.obs_noise > 0 or args.occl_dist > 0:
            rel = o[0, 21:24].clone()
            if args.obs_noise > 0:
                rel = rel + torch.tensor(gcond.normal(0.0, args.obs_noise, 3), dtype=rel.dtype, device=dev)
            if args.occl_dist > 0 and float(torch.norm(ee_world() - env.object_pos_w[0])) < args.occl_dist:
                rel = rel_last
            rel_last = rel.clone()
            o[0, 21:24] = rel
        # ---- action ----
        if mode == POLICY:
            act = s2_policy_action(o)[0]
        else:
            act, fin, rec_info = rec.act(o)
        if args.arm_noise > 0:
            act = act.clone()
            act[:5] = (act[:5] + torch.tensor(gcond.normal(0.0, args.arm_noise, 5), dtype=act.dtype, device=dev)).clamp(-1, 1)
        q6_now = env.robot.data.joint_pos[0, list(env.arm_idx[:6])].clone()
        if mode == POLICY:
            hist.append((q6_now, act[6:9].clone()))
        obs_d, _, ter, tru, _ = env.step(act.view(1, -1))
        obs = obs_d["policy"] if isinstance(obs_d, dict) else obs_d
        tot_steps += 1
        if os.environ.get("REC_CAMDIAG") and CAMS is not None and t in (0, 1):
            print("[camdiag] base cam", CAMS.world_pose("base"), "wrist", CAMS.world_pose("wrist"), "robot",
                  [round(x, 3) for x in env.robot.data.root_pos_w[0].tolist()], "yaw", round(robot_yaw(), 3),
                  "obj", [round(x, 3) for x in env.object_pos_w[0].tolist()])
            ims = CAMS.capture()
            for k, im in ims.items():
                if im is not None:
                    Image.fromarray(im).save(os.path.join(IMG_DIR, f"camdiag_{seed}_{t}_{k}.png"))
        if os.environ.get("REC_DEBUG") and t < 2:
            print("[dbg] step", t, "obj", env.object_rigid.data.root_pos_w[0].tolist(), "cache", env.object_pos_w[0].tolist(),
                  "robot", env.robot.data.root_pos_w[0].tolist())
        if bool((ter | tru).any()):
            status = "env_reset"
            break
        # ---- GT state ----
        rd = env.robot.data
        grip = float(rd.joint_pos[0, GRIP]); grip_tgt = float(rd.joint_pos_target[0, GRIP])
        cf = float(env._contact_force_per_env()[0])
        oz = objz(); up = upright()
        good = (grip < GTHR) and (cf > CTHR) and (oz > 0.05)
        good_run = good_run + 1 if good else 0
        max_good_run = max(max_good_run, good_run)
        if hold15_t < 0 and good_run >= 15:
            hold15_t = t + 1
        good_off = 0 if good else good_off + 1
        gq.append((grip - grip_tgt, cf))
        if mode == POLICY:
            t_att += 1
            if grip > GTHR + 0.1:
                att_opened = True     # the S2 reset pose has the gripper at 0 (closed); a closure counts after opening
            if att_opened and grip < GTHR:
                close_run += 1
            elif grip > GTHR + 0.1:
                close_run = 0         # re-opened: the lift-phase window ends
            if att_opened and grip < GTHR:
                att_closed = True
                if first_close_t < 0:
                    first_close_t = t
            att_good = att_good or good
        topple_run = topple_run + 1 if (up < UP_THR and not good) else 0
        arm = rd.joint_pos[0, ARM5].clone()
        armv = (arm - arm_prev) / 0.04 if arm_prev is not None else torch.zeros_like(arm)   # measured positions only
        arm_prev = arm
        if args.judge != "none" and mode == POLICY:
            near = float((arm - LIFT).abs().max()) < TRIG["pose_tol"]
            still = float(armv.abs().max()) < TRIG["vel_tol"]
            trig_run = trig_run + 1 if (att_opened and grip < GTHR and near and still) else 0
        if args.trace:
            ee_d = float(torch.norm(ee_world() - env.object_pos_w[0]))
            rows.append(np.array([t, attempt, mode, grip, grip_tgt] + arm.tolist() + rd.joint_pos_target[0, ARM5].tolist()
                                 + [cf, float(good), oz, up] + (env.object_pos_w[0, :2] - env.scene.env_origins[0, :2]).tolist()
                                 + (rd.root_pos_w[0, :2] - env.scene.env_origins[0, :2]).tolist() + [robot_yaw(), ee_d]
                                 + act.tolist() + o[0, 21:24].tolist() + [trig_run], dtype=np.float32))
        # ---- success (GT, all arms) ----
        if good_run >= HOLD_N:
            status, success_t = "success", t + 1
            break
        if args.judge == "none":
            if args.none_stop_topple and topple_run >= 100:
                status = "toppled_stop"
                break
            continue
        # ---- recovery in progress ----
        if mode == REC:
            if fin:
                recs[-1].update({"steps": t + 1 - recs[-1]["t"], "info": {k: round(v, 3) for k, v in rec_info.items()},
                                 "upright_after": round(up, 3), "toppled_during": up < UP_THR})
                if up < UP_THR:
                    status = "toppled_during_recovery"
                    break
                if rec_info.get("timeout"):
                    status = "recovery_timeout"   # did not reach the restart pose within --rec_max: recovery failed
                    break
                attempt += 1
                s2_dp.reset_envs([0], [S.dp_seed(seed, attempt, S.STREAM_S2_DP)])
                mode, t_att, trig_run = POLICY, 0, 0
                close_run, j1_done = 0, False
                att_closed, att_good, att_opened, first_close_t = False, False, False, -1
                hist.clear()
            continue
        # ---- judgment points ----
        bm = float(np.mean([x[0] for x in gq])); cm = float(np.mean([x[1] for x in gq]))
        img_cache = {}

        def get_images():
            if "x" not in img_cache:
                img_cache["x"] = CAMS.capture() if CAMS is not None else {}
            return img_cache["x"]
        bundle = {"good": good, "good_off_run": good_off, "upright": up, "grip": grip, "grip_tgt": grip_tgt,
                  "block_mean": bm, "cf_mean": cm, "jd_check": jd_check, "images": get_images}
        fail_point = None
        if not j1_done and (trig_run >= TRIG["n_static"] or t_att >= args.att_limit):
            j1_done = True
            d = judge.j1(bundle)
            gt = "held" if good else "fail"
            events.append({"pt": "J1", "t": t + 1, "t_att": t_att, "at_limit": t_att >= args.att_limit, "gt": gt,
                           "dec": d, "grip": round(grip, 3), "block": round(bm, 4), "cf": round(cm, 2),
                           "good_run": good_run, "first_close_t": first_close_t})
            save_event_images(seed, {**events[-1], "upright": round(up, 3), "objz": round(oz, 3)}, get_images() if args.cams else None)
            if d not in ("held", "unknown"):     # VLM "unknown" at J1: no intervention
                fail_point = "J1"
        # Jd: lift-phase window = gripper measured closed (after opening) for >= JD_GRACE steps (non-GT start);
        # every jd_every steps: "is the object out of the gripper now?" (GT: eval_s3 good_hold off >= 5 steps)
        if fail_point is None and close_run >= JD_GRACE:
            if close_run == JD_GRACE:
                win_k, jd_check = 0, 0
                judge.start_window(bundle, JD_NOISE_CHECKS)
            win_k += 1
            if win_k % args.jd_every == 0:
                jd_check += 1
                bundle["jd_check"] = jd_check
                d = judge.jd(bundle)
                gt = "dropped" if good_off >= 5 else "ok"
                events.append({"pt": "Jd", "t": t + 1, "gt": gt, "dec": d, "check": jd_check, "grip": round(grip, 3),
                               "block": round(bm, 4), "cf": round(cm, 2), "held_before": att_good})
                if gt == "dropped" or d == "dropped" or jd_check == 1:
                    save_event_images(seed, {**events[-1], "upright": round(up, 3), "objz": round(oz, 3)}, get_images() if args.cams else None)
                if d == "dropped":
                    fail_point = "Jd"
        if fail_point is None:
            continue
        # ---- failure: GT type + object state (paper §6), J3, recovery rule (§7) ----
        if good:
            ftype = "false_alarm"      # GT still holds: the judge was wrong
        elif fail_point == "Jd" or att_good:
            ftype = "lift_drop" if att_good else "grasp_fail"
        elif att_closed:
            ftype = "grasp_fail"
        else:
            ftype = "approach_topple" if up < UP_THR else "timeout"
        ostate = "holding" if good else ("standing" if up >= UP_THR else "toppled")
        s3 = judge.j3(bundle)
        ev3 = {"pt": "J3", "t": t + 1, "gt": "standing" if up >= UP_THR else "toppled", "dec": s3, "after": fail_point,
               "ftype": ftype, "ostate": ostate, "moved": round(float(torch.norm(env.object_pos_w[0, :2] - obj0)), 3)}
        events.append(ev3)
        save_event_images(seed, {**ev3, "upright": round(up, 3), "objz": round(oz, 3)}, get_images() if args.cams else None)
        if s3 == "toppled":
            status = "terminated_toppled"
            break
        limit = 1 if (s3 == "unknown" or ftype == "lift_drop") else 2
        if n_rec >= limit:
            status = "exhausted"
            break
        n_rec += 1
        act_kind = args.action
        ee_obj = float(torch.norm(ee_world() - env.object_pos_w[0]))
        # select features, logged at every failure (read-only; lets r_thr be fit offline from any arm)
        relo = o[0, 21:24]              # what the policy sees (C2 noise included)
        ee_b = quat_apply_inverse(rd.root_quat_w[0:1], (ee_world() - rd.root_pos_w[0]).view(1, 3))[0]
        g_o = float(torch.norm(relo[:2] - ee_b[:2]))
        bearing = math.atan2(float(relo[0]), float(relo[1]))
        ev3["sel_dist"], ev3["sel_bearing"] = round(g_o, 4), round(bearing, 4)
        if args.action == "select":
            act_kind = "backtrack" if (g_o <= args.sel_r and abs(bearing) <= 0.5) else "restart"
        if act_kind == "backtrack" and len(hist) > 0:
            rec = Backtrack(list(hist), args.bt_k)
        else:
            act_kind = "restart"
            rec = Restart(seed, attempt + 1)
        recs.append({"t": t + 1, "kind": act_kind, "after": fail_point, "ftype": ftype, "ee_obj": round(ee_obj, 3),
                     "steps_since_close": (t - first_close_t) if first_close_t >= 0 else -1})
        mode = REC
    if status is None:
        status = "budget"
    steps_used = (t + 1)
    rec_out = {"seed": seed, "cond": args.cond, "judge": args.judge if args.judge != "noisy" else judge.name,
               "action": args.action, "success": status == "success", "status": status, "success_t": success_t,
               "steps": steps_used, "saved": (args.budget - steps_used) if status != "success" else 0,
               "attempts": attempt + 1, "n_rec": n_rec, "events": events, "recs": recs,
               "max_good_run": max_good_run, "hold15": hold15_t > 0, "hold15_t": hold15_t,
               "obj_moved": round(float(torch.norm(env.object_pos_w[0, :2] - obj0)), 3),
               "vlm_calls": getattr(judge, "log", None) if judge is not None else None,
               "fusion_split": ([judge.n_exec, judge.n_vlm] if args.judge == "fusion" else None),
               "final_upright": round(upright(), 3)}
    out_fh.write(json.dumps(rec_out) + "\n")
    out_fh.flush()
    if args.trace and rows:
        np.savez_compressed(os.path.join(TRACE_DIR, f"{seed}.npz"), data=np.stack(rows), cols=np.array(TRACE_COLS))
    el = time.time() - t_start
    print(f"[rec] ep {n_ep + 1}/{len(pending)} seed={seed} {status} t={steps_used} att={attempt + 1} "
          f"rec={n_rec} | {tot_steps / max(el, 1e-6):.1f} steps/s")

out_fh.close()
c = json.load(open(cfg_path))
el = time.time() - t_start
c.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(el, 1), "steps": tot_steps,
          "steps_per_s": round(tot_steps / max(el, 1e-6), 2)})
json.dump(c, open(cfg_path, "w"), indent=1)
print(f"[rec] FINISHED {args.name}: {tot_steps} steps in {el:.0f}s")
stop_vlm_server()
os._exit(0)
