"""Per-env Diffusion Policy state for asynchronous, seeded batched rollouts.

`DiffusionPolicyAgent` (diffusion_policy.py) keeps one action queue, one
warm-start buffer and draws its sampling noise from the global RNG for the
whole batch, so envs cannot restart independently and an env's actions depend
on the batch it runs in.  `PerEnvDP` keeps, per env:
  - an action-chunk buffer + pointer (receding-horizon queue),
  - a warm-start buffer (`prev`), and
  - a torch.Generator seeded from the episode seed.
Only envs whose queue is empty re-plan; the denoising math is identical to
`DiffusionPolicyAgent._predict_normalized_action` (DDIM, warm-start t=50,
eta=0 -> the DDIM loop itself consumes no randomness).

paper.md v3 §9.  The original agent class is not modified.
"""
from __future__ import annotations

import os
import sys

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from diffusion_policy import DiffusionPolicyAgent, ResidualPolicy  # noqa: E402


class PerEnvDP(DiffusionPolicyAgent):
    """DiffusionPolicyAgent with per-env queue, warm-start buffer and noise generator."""

    def init_per_env(self, num_envs: int, strict_fp32: bool = True) -> None:
        # cuDNN's TF32 convs (torch default on Ampere) pick batch-size-dependent kernels, so an env's
        # action would change with the batch it runs in (~1e-3).  strict_fp32 turns TF32 off
        # process-wide (affects only conv/matmul precision; the UNet here is tiny) -> ~1e-7.
        if strict_fp32:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        dev = next(self.parameters()).device
        self.num_envs = int(num_envs)
        self.chunk = torch.zeros(num_envs, self.action_horizon, self.act_dim, device=dev)
        self.ptr = torch.full((num_envs,), self.action_horizon, dtype=torch.long, device=dev)
        self.prev = torch.zeros(num_envs, self.pred_horizon, self.act_dim, device=dev)
        self.gens = []
        for _ in range(num_envs):
            g = torch.Generator(device=dev)
            g.manual_seed(0)
            self.gens.append(g)

    def reset_envs(self, env_ids, seeds) -> None:
        if torch.is_tensor(env_ids):
            ids = env_ids.detach().to("cpu", torch.long).view(-1).tolist()
        else:
            ids = [int(i) for i in env_ids]
        if torch.is_tensor(seeds):
            sds = seeds.detach().to("cpu").view(-1).tolist()
        else:
            sds = list(seeds)
        if len(ids) != len(sds):
            raise ValueError(f"reset_envs: {len(ids)} env_ids vs {len(sds)} seeds")
        if not ids:
            return
        idx = torch.tensor(ids, dtype=torch.long, device=self.ptr.device)
        self.ptr[idx] = self.action_horizon
        self.prev[idx] = 0.0
        self.chunk[idx] = 0.0
        for i, s in zip(ids, sds):
            self.gens[i].manual_seed(int(s))

    @torch.no_grad()
    def act_normalized(self, obs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Normalized base action (N, act_dim) for active envs; inactive rows are 0 and do not advance."""
        if self.eta != 0.0:
            # DDIM step would draw variance noise from the global RNG -> not per-env deterministic.
            raise NotImplementedError("PerEnvDP requires eta == 0 (deterministic DDIM loop)")
        dev = self.ptr.device
        n = obs.shape[0]
        if n != self.num_envs:
            raise ValueError(f"act_normalized: obs batch {n} != num_envs {self.num_envs}")
        active = active.to(device=dev, dtype=torch.bool).view(-1)
        H, AH, A = self.pred_horizon, self.action_horizon, self.act_dim

        need = active & (self.ptr >= AH)
        if need.any():
            ids = need.nonzero(as_tuple=False).squeeze(-1)
            k = ids.numel()
            nobs = self.normalizer(obs[ids], "obs", forward=True)
            noise = torch.stack(
                [torch.randn((H, A), generator=self.gens[i], device=dev) for i in ids.tolist()], dim=0
            )
            sched = self.inference_noise_scheduler
            sched.set_timesteps(self.inference_steps)
            prev_sub = self.prev[ids]
            naction = sched.add_noise(
                prev_sub, noise,
                torch.full((k,), self.warmstart_timestep, device=dev).long(),
            )
            for t in sched.timesteps:
                noise_pred = self.model(sample=naction, timestep=t, global_cond=nobs)
                naction = sched.step(
                    model_output=noise_pred, timestep=t, sample=naction, eta=self.eta,
                ).prev_sample
            # warm-start update exactly as the original: shift the unexecuted tail, keep the rest
            prev_new = prev_sub.clone()
            prev_new[:, : H - AH, :] = naction[:, AH:, :]
            self.prev[ids] = prev_new
            self.chunk[ids] = naction[:, :AH, :]
            self.ptr[ids] = 0

        out = torch.zeros(n, A, device=dev, dtype=self.chunk.dtype)
        if active.any():
            aid = active.nonzero(as_tuple=False).squeeze(-1)
            out[aid] = self.chunk[aid, self.ptr[aid]]
            self.ptr[aid] += 1
        return out


def load_dp(path: str, device, num_envs: int, inference_steps: int = 4):
    """Load a DP BC checkpoint the same way eval_s3.py does, as a PerEnvDP."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    agent = PerEnvDP(
        obs_dim=cfg["obs_dim"], act_dim=cfg["act_dim"],
        pred_horizon=cfg["pred_horizon"], action_horizon=cfg["action_horizon"],
        num_diffusion_iters=cfg["num_diffusion_iters"], inference_steps=inference_steps,
        down_dims=cfg.get("down_dims", [64, 128, 256]),
    ).to(device)
    sd = ckpt["model_state_dict"]
    agent.model.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")})
    agent.normalizer.load_state_dict(
        {k[len("normalizer."):]: v for k, v in sd.items() if k.startswith("normalizer.")}, device=device)
    agent.eval()
    for p in agent.parameters():
        p.requires_grad = False
    agent.init_per_env(num_envs)
    return agent, cfg


def load_resip(path: str, obs_dim: int, act_dim: int, device) -> ResidualPolicy:
    """Load a ResiP checkpoint the same way eval_s3.py does (action_scale=0.1, learn_std=True)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    res = ResidualPolicy(obs_dim=obs_dim, action_dim=act_dim, action_scale=0.1, learn_std=True).to(device)
    res.load_state_dict(ckpt["residual_policy_state_dict"])
    res.eval()
    for p in res.parameters():
        p.requires_grad = False
    return res
