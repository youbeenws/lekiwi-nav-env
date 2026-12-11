"""Scripted privileged (GT-state) place controller for S4 demo generation (skill improvement, STATUS decision 16).

Why: the deployed S4 BC comes from only 18 full teleop episodes (duplicated/boosted to 710), with saturated base
commands, a start grip (0.46) far from the real S2 hand-off (~0.27), and a retract flag that does not match the
runtime latch. This expert starts from the real S2 hand-off state and produces smooth, flag-consistent demos.

Stages (per env): 0 approach (base only) -> 1 lower (joint waypoints) -> 2 release (open gripper)
-> 3 retract (joint waypoints) -> 4 close (rest pose + close gripper) -> 5 hold.
Joint waypoints and the cup target in the body frame come from thesis/skills/place_waypoints.json
(medians of the 18 full teleop demos). Body frame: x right, y forward (env._apply_action: IK vx = body vy).
All outputs are normalized env actions (arm/grip: (q - center) / half of the soft limits; base: / max vel).
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse

REST_POSE = [-0.070, -0.207, 0.203, 0.121, 0.024]
GRIP_OPEN = 1.2        # rad target when releasing (demo max opening median 1.25, release p50 ~0.6-1.0)
GRIP_CLOSED = -0.19    # rad (demo tail)


def _smooth(s: torch.Tensor) -> torch.Tensor:
    s = s.clamp(0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _ease_in(s: torch.Tensor, s0: float = 0.3) -> torch.Tensor:
    """Quadratic start up to s0, then linear: the path ends at full speed (no static end state)."""
    s = s.clamp(0.0, 1.0)
    a = 1.0 / (2.0 * s0 - s0 * s0)
    return torch.where(s < s0, a * s * s, a * s0 * s0 + 2.0 * a * s0 * (s - s0))


class PlaceExpert:
    def __init__(self, env, num_envs: int, device, wp_path: str, *, t_lower: int = 465, t_release: int = 90,
                 t_retract: int = 310, t_close: int = 90, approach_max: int = 700,
                 v_max: float = 0.08, w_max: float = 0.3, kp: float = 1.0, kw: float = 1.2,
                 acc_v: float = 0.003, acc_w: float = 0.015, squeeze: float = 0.0, tilt_gain: float = 0.1,
                 tilt_slope: float = 0.59, target_jitter=None, setdown_rate: float = 0.0,
                 pause_n: int = 0):
        self.env, self.N, self.dev = env, num_envs, device
        wp = json.load(open(wp_path))
        self.lower = torch.tensor(wp["lower"], device=device)        # (7, 5); row 0 replaced by the hand-off pose
        self.retract = torch.tensor(wp["retract"], device=device)    # (7, 5)
        self.retract[-1] = torch.tensor(REST_POSE, device=device)
        tb = wp["dest_b_at_release"]
        self.target = torch.tensor([tb[0], tb[1]], device=device)    # cup position in the body frame at release
        self.bearing_t = math.atan2(tb[0], tb[1])
        # per-episode approach target (= nominal + seeded jitter when target_jitter is set) and the hold pose for
        # station-keeping during lowering (= cup body position when lowering starts)
        self.target_jitter = target_jitter
        self.setdown_rate = setdown_rate
        # DART-style execution pauses (v4c demos): up to pause_n seeded pauses of 6-12 steps during the late lowering /
        # pre-touch set-down. The EXECUTED arm/grip target freezes while the expert's clock keeps running; the recorded
        # label (last_label) stays the expert's own action, so the demos contain static-arm, bottle-in-the-air states
        # labelled with the continuing descent (the BC stalled exactly there). Catch-up after a pause <= 12*0.004 rad.
        self.pause_n = int(pause_n)
        self.p_start = torch.full((num_envs, max(self.pause_n, 1)), -1, dtype=torch.long, device=device)
        self.p_len = torch.zeros((num_envs, max(self.pause_n, 1)), dtype=torch.long, device=device)
        self.prev_applied = torch.zeros(num_envs, 9, device=device)
        self.frozen = torch.zeros(num_envs, 6, device=device)
        self.last_label = torch.zeros(num_envs, 9, device=device)
        self.tgt = self.target.expand(num_envs, -1).clone()
        self.hold = self.target.expand(num_envs, -1).clone()
        self.T = dict(lower=t_lower, release=t_release, retract=t_retract, close=t_close, approach=approach_max)
        self.v_max, self.w_max, self.kp, self.kw, self.acc_v, self.acc_w = v_max, w_max, kp, kw, acc_v, acc_w
        self.stage = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.k = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.q_hand = torch.zeros(num_envs, 5, device=device)
        self.g_hand = torch.zeros(num_envs, device=device)
        self.base_cmd = torch.zeros(num_envs, 3, device=device)       # normalized, rate-limited
        self.settle = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.no_contact = torch.zeros(num_envs, dtype=torch.long, device=device)
        # grip squeeze: hold the gripper target `squeeze` rad tighter than the S2 hand-off target (slip fix, sweep)
        self.squeeze = squeeze
        # in-plane tilt feedback on arm3 (tilt ~ 0.53 arm1 + 0.21 arm2 + 0.59 arm3, R2 0.70 in expert_t3)
        self.tilt_gain, self.tilt_slope = tilt_gain, tilt_slope
        self.corr3 = torch.zeros(num_envs, device=device)
        self.corr1 = torch.zeros(num_envs, device=device)    # set-down: extra arm1 (lowers the bottle) until it touches
        self.low_ct = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.open_k = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        gi = env.arm_idx[5]
        print(f"[expert] gripper stiffness={float(env.robot.data.joint_stiffness[0, gi]):.4f} "
              f"damping={float(env.robot.data.joint_damping[0, gi]):.4f} "
              f"effort={float(env.robot.data.joint_effort_limits[0, gi]):.3f} squeeze={squeeze} tilt_gain={tilt_gain}")

    # ---- helpers ----
    def _q_to_act(self, q5: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Exact inverse of Skill2Env._apply_action's arm mapping (limits override if set, else soft limits;
        non-finite limits fall back to action * arm_action_scale)."""
        env = self.env
        q6 = torch.cat([q5, g.unsqueeze(-1)], dim=-1)
        if env._arm_action_limits_override is not None:
            lim = env._arm_action_limits_override
        else:
            lim = env.robot.data.soft_joint_pos_limits[:, list(env.arm_idx[:6])]
        lo, hi = lim[..., 0], lim[..., 1]
        finite = torch.isfinite(lo) & torch.isfinite(hi) & ((hi - lo) > 1e-6)
        center = torch.where(finite, 0.5 * (lo + hi), torch.zeros_like(lo))
        half = torch.where(finite, 0.5 * (hi - lo), torch.ones_like(lo))
        a = torch.where(finite, (q6 - center) / half, q6 / float(env.cfg.arm_action_scale))
        return a.clamp(-1.0, 1.0)

    def _path(self, start: torch.Tensor, wps: torch.Tensor, s: torch.Tensor, ease_in_only: bool = False) -> torch.Tensor:
        """Piecewise-linear path start -> wps[1:] driven by ONE global smoothstep progress (equal time per segment).
        The joint velocity is zero only at the two ends, not at intermediate waypoints: per-segment smoothstep made the
        arm stop at every waypoint, and the BC trained on it stalled at those static states (snap25 trial, 2026-12-11)."""
        pts = torch.cat([start.unsqueeze(1), wps[1:].unsqueeze(0).expand(start.shape[0], -1, -1)], dim=1)  # (n, K, 5)
        nseg = pts.shape[1] - 1
        x = (_ease_in(s) if ease_in_only else _smooth(s)) * nseg
        i = x.floor().long().clamp(max=nseg - 1)
        u = (x - i.float()).clamp(0.0, 1.0).unsqueeze(-1)
        a = pts.gather(1, i.view(-1, 1, 1).expand(-1, 1, 5)).squeeze(1)
        b = pts.gather(1, (i + 1).view(-1, 1, 1).expand(-1, 1, 5)).squeeze(1)
        return a + (b - a) * u

    # ---- API ----
    def reset(self, ids: torch.Tensor, seeds=None) -> None:
        """Call at S4 start: hold the current joint targets (continuity with the S2 policy's last command).
        seeds (one int per id) draw the approach-target jitter when target_jitter = (x_lo, x_hi, y_lo, y_hi) is set."""
        self.tgt[ids] = self.target
        if self.target_jitter is not None and seeds is not None:
            x0, x1, y0, y1 = self.target_jitter
            for j, sd in zip(ids.tolist(), seeds):
                r = np.random.RandomState(int(sd) % (2 ** 32))
                self.tgt[j, 0] = self.target[0] + float(r.uniform(x0, x1))
                self.tgt[j, 1] = self.target[1] + float(r.uniform(y0, y1))
        self.hold[ids] = self.tgt[ids]
        self.p_start[ids] = -1
        self.p_len[ids] = 0
        if self.pause_n > 0 and seeds is not None:
            T = int(self.T["lower"])
            for j, sd in zip(ids.tolist(), seeds):
                r = np.random.RandomState((int(sd) + 31) % (2 ** 32))
                n = int(r.randint(1, self.pause_n + 1))
                st_ = []
                for _ in range(50):   # starts >= 40 steps apart (back-to-back pauses gave a 23-step freeze)
                    # last path segment + pre-touch set-down only (arm1 >= ~2.9, path speed ~0.004-0.005 rad/step): a pause
                    # in mid-lowering (0.0103 rad/step) gave a 0.092 rad catch-up jump (demo 411001)
                    c_ = int(r.randint(T - 80, T + 60))
                    if all(abs(c_ - x) >= 40 for x in st_):
                        st_.append(c_)
                    if len(st_) == n:
                        break
                for q, c_ in enumerate(sorted(st_)):
                    self.p_start[j, q] = c_
                    self.p_len[j, q] = int(r.randint(6, 13))
        tgt = self.env.robot.data.joint_pos_target
        idx = list(self.env.arm_idx[:6])
        self.q_hand[ids] = tgt[ids][:, idx[:5]]
        self.g_hand[ids] = tgt[ids][:, idx[5]] - self.squeeze
        self.stage[ids] = 0
        self.k[ids] = 0
        self.base_cmd[ids] = self.env.actions[ids][:, 6:9]   # continue from the S2 policy's last base command
        self.corr3[ids] = 0.0
        self.corr1[ids] = 0.0
        self.low_ct[ids] = 0
        self.open_k[ids] = -1
        self.settle[ids] = 0
        self.no_contact[ids] = 0

    def inplane_tilt(self) -> torch.Tensor:
        """Bottle tilt in the arm plane (rad, + = top leaning away from the base), from GT orientation."""
        env = self.env
        rd = env.robot.data
        up_w = quat_apply(env.object_rigid.data.root_quat_w, torch.tensor([[0.0, 0.0, 1.0]], device=self.dev).expand(self.N, -1))
        up_b = quat_apply_inverse(rd.root_quat_w, up_w)
        jaw = env._fixed_jaw_body_idx
        ee_b = quat_apply_inverse(rd.root_quat_w, rd.body_pos_w[:, jaw] - rd.root_pos_w)
        h = ee_b[:, :2] / ee_b[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.atan2((up_b[:, :2] * h).sum(-1), up_b[:, 2])

    def cup_body(self) -> torch.Tensor:
        rd = self.env.robot.data
        return quat_apply_inverse(rd.root_quat_w, self.env.dest_object_pos_w - rd.root_pos_w)

    def act(self, active: torch.Tensor, has_contact: torch.Tensor) -> torch.Tensor:
        env, N, dev = self.env, self.N, self.dev
        out = torch.zeros(N, 9, device=dev)
        st, k = self.stage, self.k

        # stage 0: approach — put the cup at the demo body-frame target, arm/grip held at hand-off targets
        rel = self.cup_body()[:, :2]
        ex, ey = rel[:, 0] - self.tgt[:, 0], rel[:, 1] - self.tgt[:, 1]
        eb = torch.atan2(rel[:, 0], rel[:, 1]) - torch.atan2(self.tgt[:, 0], self.tgt[:, 1])
        mv = self.env.cfg.max_lin_vel
        mw = self.env.cfg.max_ang_vel
        want = torch.stack([(self.kp * ex).clamp(-self.v_max, self.v_max) / mv,
                            (self.kp * ey).clamp(-self.v_max, self.v_max) / mv,
                            # wz command sign is opposite to the measured yaw rate (corr(act8, yaw rate) = -0.5..-0.9 in
                            # expert_t2), so +kw*eb is the stabilizing direction
                            (self.kw * eb).clamp(-self.w_max, self.w_max) / mw], dim=-1)
        acc = torch.tensor([self.acc_v / mv, self.acc_v / mv, self.acc_w / mw], device=dev)
        s0 = st == 0
        self.base_cmd[s0] = self.base_cmd[s0] + (want[s0] - self.base_cmd[s0]).clamp(-acc, acc)
        close = (ex.abs() < 0.012) & (ey.abs() < 0.012) & (eb.abs() < 0.03)
        self.settle[:] = torch.where(s0 & close, self.settle + 1, torch.zeros_like(self.settle))
        holding_stage = (st <= 1) | ((st == 2) & (self.open_k < 0))
        if self.tilt_gain > 0:
            tilt = self.inplane_tilt()
            step = (-self.tilt_gain * tilt / self.tilt_slope).clamp(-0.01, 0.01)
            self.corr3[:] = torch.where(holding_stage & active, (self.corr3 + step).clamp(-1.2, 0.6), self.corr3)
        dq = torch.zeros(N, 5, device=dev)
        dq[:, 3] = self.corr3
        dq[:, 1] = self.corr1
        a0 = self._q_to_act(self.q_hand + dq, self.g_hand)
        out[s0, :6] = a0[s0]
        out[s0, 6:9] = self.base_cmd[s0]
        go1 = s0 & ((self.settle >= 10) | (k >= self.T["approach"]))

        self.hold[go1] = rel[go1]
        # stages 1-2 (until the gripper opens): weak station-keeping on the cup position where lowering started. With zero base command the base
        # drifted (yaw 0.02-0.04 rad/s) during lowering and the bottle landed 0.189 m from the cup (> place radius 0.18,
        # demo seed 402011).
        keep = ((st == 1) | ((st == 2) & (self.open_k < 0))) & active
        hx, hy = rel[:, 0] - self.hold[:, 0], rel[:, 1] - self.hold[:, 1]
        hb = torch.atan2(rel[:, 0], rel[:, 1]) - torch.atan2(self.hold[:, 0], self.hold[:, 1])
        want_k = torch.stack([(0.5 * self.kp * hx).clamp(-0.03, 0.03) / mv,
                              (0.5 * self.kp * hy).clamp(-0.03, 0.03) / mv,
                              (0.5 * self.kw * hb).clamp(-0.10, 0.10) / mw], dim=-1)
        self.base_cmd[keep] = self.base_cmd[keep] + (want_k[keep] - self.base_cmd[keep]).clamp(-acc, acc)
        self.base_cmd[(st >= 2) & ~keep] = 0.0
        out[keep, 6:9] = self.base_cmd[keep]

        # stage 1: lower along the demo waypoints, gripper held
        s1 = st == 1
        # v4 (setdown_rate > 0): the lowering ends at full speed and flows into the set-down; the v2/v3
        # smoothstep end was a near-static state right before the set-down (stall-prone for the BC)
        q1 = self._path(self.q_hand, self.lower, k.float() / self.T["lower"], ease_in_only=self.setdown_rate > 0)
        out[s1, :6] = self._q_to_act(q1 + dq, self.g_hand)[s1]
        go2 = s1 & (k >= self.T["lower"])

        # stage 2: set down, then release. The tilt feedback changes the wrist, so the last waypoint can leave the
        # bottle ~3 cm above the floor: lower arm1 slowly (GT object height) until it rests (objZ<0.040 for 10 steps,
        # also satisfying the runtime release latch "held & objZ<0.058 for 5 steps"), then ramp the gripper open.
        s2 = st == 2
        q_place = self.lower[-1].expand(N, -1)
        objz = env.object_pos_w[:, 2] - env.scene.env_origins[:, 2]
        setting = s2 & (self.open_k < 0)
        if self.setdown_rate > 0:
            # v4: the lowering path ends at full speed (ease-in) and arm1 keeps going at max(terminal path velocity,
            # setdown_rate) until the bottle touches or arm1 reaches its limit, then the target freezes. The target stays
            # continuous: a lead over the MEASURED angle jumped the target by ~0.15 rad (gravity sag 0.066 + lead) and
            # slammed the bottle down at ~1.2 m/s. v2/v3 had a static path end followed by a 0.003 rad/step ramp; both
            # BCs stalled there (obs has arm velocities, so the static state was in-distribution "hold").
            a1 = env.robot.data.joint_pos[:, list(env.arm_idx[:6])[1]]
            # reachable arm1 target = upper bound of the action mapping (same limits as _q_to_act), not the joint limit
            lim = (env._arm_action_limits_override if env._arm_action_limits_override is not None
                   else env.robot.data.soft_joint_pos_limits[:, list(env.arm_idx[:6])])
            a1_cap = lim[..., 1, 1] - 1e-3
            T = float(self.T["lower"])
            v_end = (self._path(self.q_hand, self.lower, torch.ones(N, device=dev), ease_in_only=True)
                     - self._path(self.q_hand, self.lower, torch.full((N,), (T - 1.0) / T, device=dev), ease_in_only=True))[:, 1]
            v1 = torch.clamp(v_end, min=self.setdown_rate)
            at_cap = (q_place[:, 1] + self.corr1) >= a1_cap - 1e-4
            go_on = setting & (objz > 0.040) & (self.low_ct == 0) & ~at_cap
            self.corr1[:] = torch.where(go_on, torch.minimum(self.corr1 + v1, a1_cap - q_place[:, 1]), self.corr1)
            at_cap = (q_place[:, 1] + self.corr1) >= a1_cap - 1e-4
        else:
            self.corr1[:] = torch.where(setting & (objz > 0.037), (self.corr1 + 0.003).clamp(max=0.5), self.corr1)
        low = objz < 0.040
        if self.setdown_rate > 0:
            # v4: the arm1 target at its cap also counts (bottle ~8 mm above the floor at the cap at seeds 407000/408000
            # -> it opened only on the 200-step timer, a static wait the BC cannot observe)
            low = low | at_cap
        self.low_ct[:] = torch.where(setting & low, self.low_ct + 1, torch.zeros_like(self.low_ct))
        n_low = 20 if self.setdown_rate <= 0 else 10
        start_open = setting & ((self.low_ct >= n_low) | (k >= 200))
        self.open_k[start_open] = k[start_open]
        ko = (k - self.open_k).float()
        g2 = torch.where(self.open_k >= 0, self.g_hand + (GRIP_OPEN - self.g_hand) * _smooth(ko / 40.0), self.g_hand)
        out[s2, :6] = self._q_to_act(q_place + dq, g2)[s2]
        self.no_contact[:] = torch.where(s2 & ~has_contact, self.no_contact + 1, torch.zeros_like(self.no_contact))
        go3 = s2 & (self.open_k >= 0) & (((ko >= 50) & (self.no_contact >= 10)) | (ko >= self.T["release"]))

        # stage 3: retract. First back up along the last two lowering segments with the same wrist/arm1 corrections
        # (that path brought the held bottle straight down, so the open jaws slide up along the bottle axis), then follow
        # the demo retract waypoints. A direct path rotated the open jaw through the bottle (topples at demo seeds 402004,
        # 402033; a 0.35 rad arm1 lift-off cleared only 2.3 cm).
        s3 = st == 3
        T_UP = 120
        up_wps = self.lower[[6, 5, 4]]
        q_up = self._path(q_place, up_wps, k.float() / T_UP) + dq
        q_top = self.lower[4].expand(N, -1) + dq
        q3 = torch.where((k < T_UP).unsqueeze(-1), q_up,
                         self._path(q_top, self.retract[1:], (k - T_UP).float() / self.T["retract"]))
        out[s3, :6] = self._q_to_act(q3, torch.full((N,), GRIP_OPEN, device=dev))[s3]
        go4 = s3 & (k >= self.T["retract"] + T_UP)

        # stage 4/5: rest pose, close the gripper
        s4 = st >= 4
        g4 = GRIP_OPEN + (GRIP_CLOSED - GRIP_OPEN) * _smooth(k.float() / 60.0)
        g4 = torch.where(st == 5, torch.full_like(g4, GRIP_CLOSED), g4)
        rest = torch.tensor(REST_POSE, device=dev).expand(N, -1)
        out[s4, :6] = self._q_to_act(rest, g4)[s4]
        go5 = (st == 4) & (k >= self.T["close"])

        # transitions
        k[active] += 1
        for go, nxt in ((go1, 1), (go2, 2), (go3, 3), (go4, 4), (go5, 5)):
            m = go & active
            st[m] = nxt
            k[m] = 0
        out[~active] = 0.0
        out = torch.nan_to_num(out, nan=0.0)
        self.last_label = out.clone()
        if self.pause_n > 0:
            # lowering-relative step of the step just computed (stage/k were already advanced for the transitions)
            T = int(self.T["lower"])
            lk = torch.where(self.stage == 1, self.k - 1, torch.where(self.stage == 2, T + self.k - 1, torch.full_like(self.k, -10 ** 6)))
            pre_touch = (self.stage == 1) | ((self.stage == 2) & (self.open_k < 0) & (self.low_ct == 0))
            inside = ((lk.unsqueeze(1) >= self.p_start) & (lk.unsqueeze(1) < self.p_start + self.p_len) & (self.p_start >= 0)).any(1)
            first = ((lk.unsqueeze(1) == self.p_start) & (self.p_start >= 0)).any(1)
            # only while the bottle is > 2 cm above the floor: the catch-up after a pause near the floor drove it down at
            # 0.65 m/s (demo 410000)
            objz_now = self.env.object_pos_w[:, 2] - self.env.scene.env_origins[:, 2]
            pz = inside & pre_touch & active & (objz_now > 0.055)
            self.frozen[first & pz] = self.prev_applied[first & pz, :6]
            out[pz, :6] = self.frozen[pz]
        self.prev_applied = out.clone()
        return out
