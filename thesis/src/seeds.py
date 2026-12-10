"""Seed sets and per-episode random draws (paper.md §3/§5: paired, seed-fixed).

Every random quantity for an episode is drawn from numpy Generators keyed by
(episode seed, attempt, stream), so the draws do not depend on batch
composition, env slot or the order in which other envs consume randomness.
"""
from __future__ import annotations

import math

import numpy as np

SEED_BASE = {"calibration": 100000, "dev": 200000, "test": 300000, "demo": 400000}  # demo = expert demo collection only

STREAM_S2_INIT = 0
STREAM_S2_DP = 1
STREAM_S4_INIT = 2
STREAM_S4_DP = 3


def episode_seeds(split: str, n: int, offset: int = 0) -> list[int]:
    base = SEED_BASE[split]
    return [base + offset + i for i in range(n)]


def _rng(seed: int, attempt: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(attempt), int(stream)])


def draw_s2_init(seed: int, attempt: int, *, dist_min: float, dist_max: float,
                 heading_std: float, heading_clip: float, root_xy_std: float = 0.1) -> dict:
    """Skill2Env._reset_idx distribution (DR off): root xy noise N(0, 0.1),
    object at uniform angle / uniform distance around the base, robot +y facing
    the object plus clipped Gaussian heading noise, uniform object yaw."""
    g = _rng(seed, attempt, STREAM_S2_INIT)
    root_dxy = g.normal(0.0, root_xy_std, size=2)
    obj_angle = g.uniform(0.0, 2.0 * math.pi)
    obj_dist = g.uniform(dist_min, dist_max)
    heading = float(np.clip(g.normal(0.0, heading_std), -heading_clip, heading_clip))
    obj_yaw = g.uniform(-math.pi, math.pi)
    return {
        "root_dx": float(root_dxy[0]), "root_dy": float(root_dxy[1]),
        "obj_angle": float(obj_angle), "obj_dist": float(obj_dist),
        "heading": heading, "obj_yaw": float(obj_yaw),
    }


def draw_s4_init(seed: int, attempt: int, *, dist_min: float = 0.6, dist_max: float = 0.9,
                 angle_max: float = 0.5) -> dict:
    """eval_s3.respawn_dest_for_env_ids / train_resip combined hand-off distribution."""
    g = _rng(seed, attempt, STREAM_S4_INIT)
    return {
        "dist": float(g.uniform(dist_min, dist_max)),
        "angle": float(g.uniform(-angle_max, angle_max)),
        "yaw": float(g.uniform(-math.pi, math.pi)),
    }


def dp_seed(seed: int, attempt: int, stream: int) -> int:
    return int(_rng(seed, attempt, stream).integers(0, 2**31 - 1))
