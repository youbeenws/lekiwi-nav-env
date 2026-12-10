"""Scripted carry controller (skill improvement, STATUS decision 16): S3 demo generator / reference.

Differences from collect_carry.py (the generator of the deployed carry BC demos):
  1. arm + gripper targets = the S2 policy's last joint *targets* at hand-off, not the measured joint positions.
     The jaw is blocked by the bottle, so the measured gripper position (~0.30) is looser than the S2 target (~0.23);
     commanding the measured position removes the squeeze (position-drive error) that holds the bottle.
  2. base command is rate-limited (no velocity steps at carry start and at direction switches).
Base commands keep collect_carry's action-space directions (linear 0.7 -> 0.35 m/s, turn 0.33 -> ~1 rad/s).
"""
from __future__ import annotations

import torch


class CarryExpert:
    def __init__(self, env, num_envs: int, device, *, acc_lin: float = 0.006, acc_ang: float = 0.004, squeeze: float = 0.0):
        # acc_* in normalized action units per step (0.006 * 0.5 m/s / 0.04 s = 0.075 m/s^2 -> 0.35 m/s in ~2.3 s)
        self.env, self.N, self.dev = env, num_envs, device
        self.acc = torch.tensor([acc_lin, acc_lin, acc_ang], device=device)
        self.q_tgt = torch.zeros(num_envs, 6, device=device)
        self.base = torch.zeros(num_envs, 3, device=device)
        self.squeeze = squeeze   # gripper target this much tighter than the S2 hand-off target (slip fix)

    def _q_to_act(self, q6: torch.Tensor) -> torch.Tensor:
        env = self.env
        lim = env._arm_action_limits_override if env._arm_action_limits_override is not None \
            else env.robot.data.soft_joint_pos_limits[:, list(env.arm_idx[:6])]
        lo, hi = lim[..., 0], lim[..., 1]
        fin = torch.isfinite(lo) & torch.isfinite(hi) & ((hi - lo) > 1e-6)
        cen = torch.where(fin, 0.5 * (lo + hi), torch.zeros_like(lo))
        hal = torch.where(fin, 0.5 * (hi - lo), torch.ones_like(lo))
        return torch.where(fin, (q6 - cen) / hal, q6 / float(env.cfg.arm_action_scale)).clamp(-1.0, 1.0)

    def reset(self, ids: torch.Tensor) -> None:
        tgt = self.env.robot.data.joint_pos_target
        self.q_tgt[ids] = tgt[ids][:, list(self.env.arm_idx[:6])]
        self.q_tgt[ids, 5] -= self.squeeze
        self.base[ids] = self.env.actions[ids][:, 6:9]

    def act(self, active: torch.Tensor, init6: torch.Tensor, dir_act: torch.Tensor, k_seg: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.N, 9, device=self.dev)
        self.base[active] = self.base[active] + (dir_act[active] - self.base[active]).clamp(-self.acc, self.acc)
        out[:, :6] = self._q_to_act(self.q_tgt)
        out[:, 6:9] = self.base
        out[~active] = 0.0
        return torch.nan_to_num(out, nan=0.0)
