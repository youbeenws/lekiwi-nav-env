# thesis RESULTS (working copy; numbers are final only after the 12/15 freeze)

Stack: Isaac Sim 6.0.1 (pip, PhysX 110.1), Isaac Lab 2.2.0, RTX 3090, num_envs = 1, sequential, `sim.reset()` before
every episode (bitwise deterministic per seed). Seeds: calibration 100000+, dev 200000+, test 300000+ (`thesis/src/seeds.py`).

## 0. Setup records

### VLM judge (paper §6, §9)
| item | value |
|---|---|
| model | `Qwen/Qwen3-VL-8B-Instruct`, HF revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| precision | **bf16** weights and compute (`torch_dtype=torch.bfloat16`), no quantization; 16.3 GiB on the GPU |
| decoding | greedy (`do_sample=False`) = temperature 0; `max_new_tokens` 8; answers parsed to fixed words, anything else = "unknown" |
| serving | local, Hugging Face transformers 5.27.0 + torch 2.11.0+cu128, OpenAI-compatible `/v1/chat/completions` (`thesis/scripts/local_vlm_server.py`), one request at a time, on the same RTX 3090 as the simulator (no A100 rental, user-approved 12/11) |
| input | 2 images per question: wrist camera, then base camera, 640x400 JPEG (base64), prompt files `thesis/prompts/<ver>/` |
| latency | ~0.3 s per question (smoke test) |

- Exp3 (judge accuracy) is run **offline on the images saved at the judgment points** (`thesis/scripts/vlm_offline.py`), so it doesn't share the GPU with the simulator. Closed-loop VLM/Fusion arms (paper §9: Exp1 C0, C2) use the same server and settings.

## 1. Why S2 is 42% here and the checkpoint is named "64%" (no new runs: Phase 0, stack A/B and calibration results)

Same S2 policy throughout (`dp_bc_small/dp_bc_epoch150.pt` + ResiP `resip64%.pt`). Calibration seeds 100000–100099; each row changes one thing from the row above.

| # | setting | metric | S2 success | source |
|---|---|---|---|---|
| a | training's own EVAL code (unmodified `train_resip.py`), Isaac 5.0, 512 envs, one 700-step attempt, batched DP noise | held ≥ 15 steps | 31.8% | `thesis/logs/trainres_evalcheck_20261210_231344.log` |
| b | our runner, 100 envs, **per-env seeded DP noise**, grip 0.30, delay 1 | held ≥ 15 | 33% | R4 g030 d1 (`r4_g030_d1`) |
| c | **num_envs 100 → 1** | held ≥ 15 | **63%** [53, 72] | `s2_e1_g030_d1_x2` |
| d | **Isaac 5.0 → 6.0.1** | held ≥ 15 | 66% [56, 75] | `s2_e1_g030_d1_x2_i601` |
| e | **success criterion held ≥ 15 → held ≥ 200 consecutive** (the S2→S4 hand-off rule) | held ≥ 200 | 52% [42, 62] | same run |
| f | **`sim.reset()` before every episode** (order-independent, reproducible) | held ≥ 200 | 39% [30, 49] (held ≥ 15: 62%) | `p0_s2_c0_cal` |
| g | Exp1 runner, no-detection arm (one continuous run, budget 4200, the policy may re-try by itself) | held ≥ 200 within budget | **42%** [33, 52] | `e1cal_c0_none` |

Settings that make no difference:
- **Delay and gripper scale** (R4, 100 envs, held ≥ 200): g0.30/d1 17%, g0.30/d0 14%, g0.25/d1 16%, g0.25/d0 19%. The CIs all overlap.
- **DP noise structure**: training code with batched noise (a) gives 31.8%, per-env seeded noise (b) gives 33%.

Paired tests on the same seeds:
- c vs b on held ≥ 200 (44% vs 17%): exact McNemar p = 1.4e-5.
- f vs e: 10 vs 23 discordant, p = 0.035.
- g vs f: 17 vs 14 discordant, p = 0.72.

Reading:
- "64%" matches the **held ≥ 15 steps, single attempt, few envs** number (62–66% at env=1 in every stack and protocol: rows c, d, f). No surviving log shows how "64%" was measured. With 512 envs, training's own EVAL code gives 31.8% locally.
- The thesis counts S2 success as **held for 200 consecutive steps** (training's S2→S4 hand-off rule). This criterion accounts for 14–23 points of the drop.
- Running every episode from a fresh `sim.reset()` makes results reproducible and order-independent. It costs another 13 points on held ≥ 200, but not on held ≥ 15 (66 → 62). The 52% without reset was one draw of an order-dependent process. Why carried-over simulator state helps long holds was not investigated.
- The env-count effect (row b → c) is large and statistically confirmed. Every thesis run uses env=1. Its cause (multi-env GPU PhysX) was not investigated.
- Decision: proceed with this S2 policy without retraining (user-approved 12/11). The paper's question doesn't depend on the absolute baseline.

## 2. Exp1 calibration (calibration seeds, no-detection arm)

Strength rule (revised 12/11, STATUS decision 23): pick the strongest queued variant with success ≥ 20%. The condition is kept only if that success is < 35%, i.e. clearly below C0 = 42%. No further calibration after the queued variants.

| condition | setting | N | success |
|---|---|---|---|
| C0 | nominal | 100 | 42.0% [32.8, 51.8] |
| C1a | obj dist 0.6–1.5 m, heading std 0.6, clip ±1.0 | 50 | 46% |
| C1b | dist 0.6–1.8, heading std 1.0, clip ±1.5 | 50 | 38.0% [25.9, 51.8] |
| C1c | dist 0.6–1.8, heading std 2.0, clip ±π | (running) | 10/39 = 25.6% |
| C2a | rel-obs noise σ 0.02, occlusion < 0.15 m | 50 | 32% |
| C2b | σ 0.04, occlusion < 0.20 m | (queued) | |
| C3a | delay 2, arm noise σ 0.02 | 50 | 34.0% [22.4, 47.8] |
| C3b | delay 3, arm noise σ 0.02 | (queued) | |
| C3c | delay 3, arm noise σ 0.05 | (queued) | |

## 3. Exp1 C0, first-failure analysis (calibration pair `e1cal_c0_none` vs `e1cal_c0_gt`, N = 50; `thesis/scripts/analyze_first_failure.py`)

**Pairing check.**
- All 20 GT episodes with no failure decision give the identical result (success and success step) in both arms.
- In all 50 pairs, joint angles, gripper, object and base poses and actions are **bitwise identical up to the first failure decision**.
- The logged contact-force magnitude alone differs by float32 rounding (relative ≤ 3.5e-7, values ~10–30 N vs the 0.55 threshold). This changes no state or decision.

**What the no-detection arm's failures look like.**
- All 29 failures end toppled (`toppled_stop`).
- Split by the object state at the first failure decision (taken from the GT arm, i.e. the same trajectory):

| state at the first failure decision | n | of failures | failure types |
|---|---|---|---|
| toppled already (unrecoverable) | 16 | 55% | grasp_fail 10, lift_drop 6 |
| standing (recoverable), later knocked over by the policy that keeps running | 13 | 45% | lift_drop 9, grasp_fail 4 |
| holding | 0 | | |

- In the 13 recoverable cases the no-detection policy toppled the bottle a median 129 steps after the first failure decision (range 24–867).
- So the final "100% toppled" overstates what recovery can't fix: **44.8% [28.4, 62.5] of failures are recoverable at the first failure** (paper's 30% threshold met).
- Upper bound (no-detection successes + recoverable first failures) = **34/50 = 68.0%** [54.2, 79.2].
- GT restart rescued 5 of the 13 recoverable ones. The other 8: second failure after the retry (exhausted) 5, retry ended toppled 2, toppled during the recovery motion 1.
- GT arm: 26/50 = 52.0%, broken 0 (exact McNemar 5 vs 0, p = 0.0625 at N = 50).
- The unrecoverable 32% of episodes (16/50) are mostly topples during the grasp attempt itself (grasp_fail toppled 10). Earlier detection can't help those. The policy needs to get better.

Main experiment numbers (test seeds, N = 200) will replace these.
