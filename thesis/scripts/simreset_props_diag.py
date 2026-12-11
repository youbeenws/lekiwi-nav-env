#!/usr/bin/env python3
"""Does sim.reset() (used before every episode by the thesis runners) change any physics value?
Builds the env exactly like rec_runner.py, then dumps every value the PhysX tensor views expose (joint stiffness /
damping / armature / friction / limits / max force / max velocity, masses, inertias, COMs, shape materials = static /
dynamic friction + restitution, contact / rest offsets, gravity flags) plus the Isaac Lab buffers and all physics USD
attributes (solver iteration counts, physics scene, materials), at
  A: after env.reset()   B: after sim.reset() + _reset_idx (= runner episode start)   C: after 200 steps + 2nd sim.reset()
and reports every key whose values differ. Writes thesis/results/simreset_props_diag.json."""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from isaaclab.app import AppLauncher  # noqa: E402

OBJ_DIR = os.path.expanduser("~/isaac-objects/mujoco_scanned_objects/models")
p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import omni.usd  # noqa: E402
from lekiwi_skill2_eval import Skill2Env, Skill2EnvCfg  # noqa: E402

# == rec_runner.py cfg ==
cfg = Skill2EnvCfg()
cfg.scene.num_envs = 1
cfg.sim.device = "cuda:0"
cfg.enable_domain_randomization = False
cfg.arm_limit_write_to_sim = False
cfg.episode_length_s = 3600.0
cfg.max_dist_from_origin = 50.0
cfg.dr_action_delay_steps = 1
cfg.object_usd = f"{OBJ_DIR}/5_HTP/model_clean.usd"
cfg.dest_object_usd = f"{OBJ_DIR}/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd"
cfg.gripper_contact_prim_path = "/World/envs/env_.*/Robot/Moving_Jaw_08d_v1"
cfg.object_scale = 0.7
cfg.dest_object_scale = 0.56
cfg.dest_object_mass = 50.0
cfg.grasp_success_height = 100.0
cfg.grasp_max_object_dist = 0.50
env = Skill2Env(cfg=cfg)

GETTERS = ["get_dof_stiffnesses", "get_dof_dampings", "get_dof_armatures", "get_dof_friction_coefficients",
           "get_dof_friction_properties", "get_dof_max_forces", "get_dof_max_velocities", "get_dof_limits",
           "get_masses", "get_inv_masses", "get_coms", "get_inertias", "get_inv_inertias", "get_material_properties",
           "get_contact_offsets", "get_rest_offsets", "get_disable_gravities", "get_disable_simulations"]


def view_dump(prefix, view, out):
    for g in GETTERS:
        f = getattr(view, g, None)
        if f is None:
            continue
        try:
            v = f()
            v = v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
            out[f"{prefix}.{g}"] = np.asarray(v, dtype=np.float64).ravel().tolist()
        except Exception as e:
            out[f"{prefix}.{g}"] = f"ERR {type(e).__name__}"


def usd_dump(out):
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not (path.startswith("/World/envs/env_0") or "physicsScene" in path or "PhysicsScene" in path
                or "Material" in path or "material" in path):
            continue
        for a in prim.GetAttributes():
            n = a.GetName()
            if n.startswith(("physx", "physics:", "drive:", "physxJoint", "physxArticulation", "physxRigidBody",
                             "physxScene", "physxMaterial", "physxCollision")):
                v = a.Get()
                try:
                    v = float(v) if isinstance(v, (int, float, bool)) else str(v)
                except Exception:
                    v = str(v)
                out[f"usd:{path}.{n}"] = v


def dump(tag):
    out = {}
    view_dump("robot", env.robot.root_physx_view, out)
    view_dump("object", env.object_rigid.root_physx_view, out)
    view_dump("dest", env._dest_object_rigid.root_physx_view, out)
    d = env.robot.data
    for k in ("joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff", "joint_pos_limits",
              "soft_joint_pos_limits", "joint_vel_limits", "joint_effort_limits", "default_joint_stiffness",
              "default_joint_damping"):
        if hasattr(d, k):
            try:
                out[f"lab.robot.{k}"] = getattr(d, k).detach().cpu().double().numpy().ravel().tolist()
            except Exception as e:
                out[f"lab.robot.{k}"] = f"ERR {type(e).__name__}"
    for name, act in env.robot.actuators.items():
        for k in ("stiffness", "damping", "armature", "friction", "effort_limit", "velocity_limit"):
            v = getattr(act, k, None)
            if isinstance(v, torch.Tensor):
                out[f"lab.act.{name}.{k}"] = v.detach().cpu().double().numpy().ravel().tolist()
    if env._arm_action_limits_override is not None:
        out["env.arm_action_limits_override"] = env._arm_action_limits_override.detach().cpu().double().numpy().ravel().tolist()
    out["env.max_lin_vel"], out["env.max_ang_vel"] = float(env.cfg.max_lin_vel), float(env.cfg.max_ang_vel)
    pc = env.sim.cfg.physx
    for k in ("solver_type", "min_position_iteration_count", "max_position_iteration_count",
              "min_velocity_iteration_count", "max_velocity_iteration_count", "enable_ccd", "enable_stabilization",
              "bounce_threshold_velocity", "friction_offset_threshold", "friction_correlation_distance"):
        if hasattr(pc, k):
            out[f"simcfg.physx.{k}"] = getattr(pc, k)
    out["simcfg.dt"] = env.sim.cfg.dt
    out["simcfg.gravity"] = list(env.sim.cfg.gravity)
    usd_dump(out)
    print(f"[props] {tag}: {len(out)} keys")
    return out


def compare(a, b, ta, tb):
    diffs = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "MISSING"), b.get(k, "MISSING")
        if isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb):
            x, y = np.asarray(va, float), np.asarray(vb, float)
            same = np.array_equal(np.nan_to_num(x, nan=1e30), np.nan_to_num(y, nan=1e30))
            if not same:
                diffs.append({"key": k, "max_abs": float(np.nanmax(np.abs(x - y))), ta: va[:12], tb: vb[:12]})
        elif va != vb:
            diffs.append({"key": k, ta: va if not isinstance(va, list) else va[:12],
                          tb: vb if not isinstance(vb, list) else vb[:12]})
    print(f"[props] {ta} vs {tb}: {len(diffs)} keys differ")
    for d in diffs[:40]:
        print(f"[props]   {json.dumps(d)[:400]}")
    return diffs


env.reset()
A = dump("A after env.reset")
idt = torch.zeros(1, dtype=torch.long, device=env.device)
env.sim.reset()
env._reset_idx(idt)
env.scene.write_data_to_sim()
env.sim.forward()
B = dump("B after sim.reset + _reset_idx")
act = torch.zeros(1, 9, device=env.device)
act[0, 7] = 0.3
for _ in range(200):
    env.step(act)
env.sim.reset()
env._reset_idx(idt)
env.scene.write_data_to_sim()
env.sim.forward()
C = dump("C after 200 steps + 2nd sim.reset")
res = {"n_keys": len(A), "A_vs_B": compare(A, B, "A", "B"), "B_vs_C": compare(B, C, "B", "C"),
       "A_values_sample": {k: (v[:12] if isinstance(v, list) else v) for k, v in A.items()
                           if k.startswith(("robot.get_dof_stiff", "robot.get_dof_damp", "object.get_masses",
                                            "object.get_material", "dest.get_masses", "simcfg"))}}
json.dump(res, open(os.path.join(REPO, "thesis", "results", "simreset_props_diag.json"), "w"), indent=1)
print("[props] done")
os._exit(0)
