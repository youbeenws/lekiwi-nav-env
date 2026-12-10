"""Unit tests for thesis/src/per_env_dp.py (no Isaac Sim needed).

Run from the repo root:
    ~/miniconda3/envs/env_isaaclab/bin/python thesis/scripts/test_per_env_dp.py
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "thesis", "src"))

import diffusion_policy  # noqa: E402
from diffusion_policy import DiffusionPolicyAgent  # noqa: E402
from per_env_dp import load_dp  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPTS = {
    "S2_30D": os.path.join(REPO, "checkpoints/dp_bc_small/dp_bc_epoch150.pt"),
    "S4_55D": os.path.join(REPO, "checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt"),
}
B = 6
STEPS = 48            # 6 replans at action_horizon 8
ATOL_EQ = 1e-6        # (a) original-vs-per-env, same batch
ATOL_BATCH = 1e-5     # (b)-(d) subset composition may change cuDNN kernels slightly
SEEDS = [11, 22, 33, 44, 55, 66]

failures = []


def report(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def load_orig(path):
    ckpt = torch.load(path, map_location=DEV, weights_only=False)
    cfg = ckpt["config"]
    a = DiffusionPolicyAgent(
        obs_dim=cfg["obs_dim"], act_dim=cfg["act_dim"],
        pred_horizon=cfg["pred_horizon"], action_horizon=cfg["action_horizon"],
        num_diffusion_iters=cfg["num_diffusion_iters"], inference_steps=4,
        down_dims=cfg.get("down_dims", [64, 128, 256]),
    ).to(DEV)
    sd = ckpt["model_state_dict"]
    a.model.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")})
    a.normalizer.load_state_dict(
        {k[len("normalizer."):]: v for k, v in sd.items() if k.startswith("normalizer.")}, device=DEV)
    a.eval()
    return a


def make_obs_seq(agent, n_envs, steps, seed=123):
    """Raw obs inside the normalizer range, different every step and env."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    seq = []
    for _ in range(steps):
        x = torch.rand(n_envs, agent.obs_dim, generator=g) * 1.6 - 0.8
        seq.append(agent.normalizer(x.to(DEV), "obs", forward=False))
    return seq


def run_per(agent, obs_seq, seeds, active_fn=None, reset_at=None):
    """Run PerEnvDP; returns list of (N, A) outputs. reset_at: {step: (env_ids, seeds)} applied before acting."""
    n = obs_seq[0].shape[0]
    agent.init_per_env(n)
    agent.reset_envs(list(range(n)), seeds)
    outs = []
    for t, obs in enumerate(obs_seq):
        if reset_at and t in reset_at:
            agent.reset_envs(*reset_at[t])
        active = torch.ones(n, dtype=torch.bool, device=DEV) if active_fn is None else active_fn(t, n)
        outs.append(agent.act_normalized(obs, active).clone())
    return outs


def test_ckpt(tag, path):
    per, _ = load_dp(path, DEV, num_envs=B, inference_steps=4)
    print(f"[{tag}] eta={per.eta} warmstart_t={per.warmstart_timestep} H={per.pred_horizon} "
          f"AH={per.action_horizon} inference_steps={per.inference_steps} device={DEV}")
    obs_seq = make_obs_seq(per, B, STEPS)

    # (a) equivalence with the original agent when all envs start together
    orig = load_orig(path)
    orig.reset()
    mirror = []
    for s in SEEDS:
        g = torch.Generator(device=DEV)
        g.manual_seed(s)
        mirror.append(g)
    H, A = per.pred_horizon, per.act_dim
    real_randn = torch.randn
    n_replans = [0]

    def fake_randn(*size, **kw):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else tuple(size)
        assert shape == (B, H, A), f"unexpected randn shape {shape}"
        n_replans[0] += 1
        return torch.stack([real_randn((H, A), generator=g, device=DEV) for g in mirror], dim=0)

    per_outs = run_per(per, obs_seq, SEEDS)
    orig_outs = []
    for obs in obs_seq:
        diffusion_policy.torch.randn = fake_randn
        try:
            with torch.no_grad():
                orig_outs.append(orig.base_action_normalized(obs).clone())
        finally:
            diffusion_policy.torch.randn = real_randn
    md = max((p - o).abs().max().item() for p, o in zip(per_outs, orig_outs))
    report(f"[{tag}] (a) equals original agent ({STEPS} steps, {n_replans[0]} replans)",
           md <= ATOL_EQ and n_replans[0] >= 5, f"max|diff|={md:.2e}")

    # (b) batch-composition independence: env k alone == env k in batch of 6
    k = 4
    solo, _ = load_dp(path, DEV, num_envs=1, inference_steps=4)
    solo_outs = run_per(solo, [o[k:k + 1] for o in obs_seq], [SEEDS[k]])
    md = max((p[k] - s[0]).abs().max().item() for p, s in zip(per_outs, solo_outs))
    report(f"[{tag}] (b) env{k} alone == env{k} in batch of {B}", md <= ATOL_BATCH, f"max|diff|={md:.2e}")

    # (c) resetting env 2 mid-run leaves the other envs unchanged
    reset_outs = run_per(per, obs_seq, SEEDS, reset_at={13: ([2], [999])})
    others = [i for i in range(B) if i != 2]
    md = max((p[others] - r[others]).abs().max().item() for p, r in zip(per_outs, reset_outs))
    changed = max((p[2] - r[2]).abs().max().item() for p, r in zip(per_outs[13:], reset_outs[13:]))
    report(f"[{tag}] (c) reset env2@13 leaves others unchanged (env2 itself changes)",
           md <= ATOL_BATCH and changed > 1e-3, f"others max|diff|={md:.2e}, env2 diff={changed:.2e}")

    # (d) inactive env does not advance: env3 off for steps 10..14
    def act_fn(t, n):
        a = torch.ones(n, dtype=torch.bool, device=DEV)
        if 10 <= t <= 14:
            a[3] = False
        return a

    d_outs = run_per(per, obs_seq, SEEDS, active_fn=act_fn)
    zero_ok = all(d_outs[t][3].abs().max().item() == 0.0 for t in range(10, 15))
    # env3 planned at step 8; steps 8,9 used ptr 0,1; steps 15..20 should use ptr 2..7 == per_outs steps 10..15
    md_cont = max((d_outs[15 + j][3] - per_outs[10 + j][3]).abs().max().item() for j in range(6))
    md_pre = max((d_outs[t][3] - per_outs[t][3]).abs().max().item() for t in range(10))
    others3 = [i for i in range(B) if i != 3]
    md_oth = max((p[others3] - d[others3]).abs().max().item() for p, d in zip(per_outs, d_outs))
    ok = zero_ok and md_cont <= ATOL_BATCH and md_pre <= ATOL_BATCH and md_oth <= ATOL_BATCH
    report(f"[{tag}] (d) inactive env3 returns 0, resumes its chunk", ok,
           f"zeros={zero_ok} resume max|diff|={md_cont:.2e} pre={md_pre:.2e} others={md_oth:.2e}")


if __name__ == "__main__":
    for tag, path in CKPTS.items():
        test_ckpt(tag, path)
    print("ALL PASS" if not failures else f"FAILED: {failures}")
    sys.exit(1 if failures else 0)
