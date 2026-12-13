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
| input | 640x400 JPEG (base64), prompt files `thesis/prompts/<ver>/`; cameras per question from `keys.json`. **Frozen prompt v12** (chosen on dev images only, STATUS decision 24): J1, Jd = wrist image only, binary answer (HELD / NOT_HELD, HELD / DROPPED); J3 = wrist + base images (STANDING / TOPPLED / UNKNOWN); J4 = wrist image, "is a round white cap visible right above the fingers?" (PLACED / NOT_PLACED) |
| dev accuracy | S2 (`e3dev_s2_gt`, 100 dev episodes): balanced accuracy J1 0.97 (n=51), Jd 0.95 (n=154), J3 0.83 (n=85); J3 errors are toppled bottles hidden behind the arm in the base view. S4 (`e3dev_s4`, 60): J4 0.93 (n=40, 5 not placed), J3 after a drop 12/12 |
| latency | p50 0.23–0.28 s per question (dev run) |

- Exp3 (judge accuracy) is run **offline on the images saved at the judgment points** (`thesis/scripts/vlm_offline.py`), so it doesn't share the GPU with the simulator. Closed-loop VLM/Fusion arms (paper §9: Exp1 C0, C2) use the same server and settings.

### Simulator stack (which version produced which result)
- **Known difference: training on Isaac Sim 5.0 (server; PhysX 107.3), evaluation on Isaac Sim 6.0.1 (local, pip; PhysX 110.1.13).**
  - 5.0 cannot render on this machine's driver, and the VLM judge needs camera images (STATUS decision 14, user-confirmed).
  - Evidence that the policy behaves the same on both, same seeds, S2 alone, env=1 (§1 rows c, d):
    - held ≥ 15: 63% on 5.0 vs 66% on 6.0.1.
    - held ≥ 200: 44% vs 52%, paired McNemar p = 0.28.
  - On 6.0.1 with `sim.reset()` and the Exp1 runner, the no-detection arm gives held ≥ 15 = **64%** (`e1cal_c0_none`), which matches the checkpoint name.
- **Every thesis result is from 6.0.1**: all calibration runs (`e1cal_*`), Phase 0 S2 (`p0_s2_c0_cal`), S4/S3 skill evals (`s4eval_*`, `carry_eval_*`), image sets (`e3dev_*`). Each run's log shows `omni.physx.gpu-110.1.13`.
- 5.0 numbers appear only as labelled context rows in §1 and §4: R0-ref, R4, R5, stack-A run `s2_e1_g030_d1_x2`, the training-code check. Their logs load `~/isaacsim` Kit `Isaac-Sim/5.0`. Each has a 6.0.1 counterpart, so nothing needs re-running.
- **Version of every result file** (checked 12/12 from each run's own log: `omni.physx.gpu-110.1.13` = 6.0.1, `Isaac-Sim/5.0` Kit = 5.0):

| result files (`thesis/results/`) | Isaac Sim | used where |
|---|---|---|
| `e1_*` (Exp1 main, NoisyGT), `e1cal_*` (all calibration incl. gt2, exec, bt25/51/102) | 6.0.1 | §2, §3, §5 |
| `e3dev_s2_gt`, `e3dev_s4` (VLM dev images), `s4cal_q01`, `s4eval_*` (S4 BC selection) | 6.0.1 | §0, §4, §6 |
| `p0_s2_c0_cal`, `r6_e1_final_i601`, `s2_e1_g030_d1_x2_i601` (6.0.1 counterparts of the 5.0 rows) | 6.0.1 | §1 |
| `carry_eval_base`, `carry_eval_bcv2` (S3 carry; `.first17` is a truncated copy of `carry_eval_base`) | 6.0.1 | STATUS |
| `r4_*`, `r4b_g030_d1`, `r5_final`, `r5_iter80`, `s2_e1_g030_d1_x2` (8 runs) | **5.0** | §1 context rows only |

  Of 57 result files: 48 runs on 6.0.1, 8 on 5.0 (the §1 context rows, each with a 6.0.1 counterpart), 1 truncated copy. No number in §2–§6 comes from 5.0.
- Crash handling: the job queue (`thesis/scripts/run_queue.sh`) watches each job. It kills a job whose log is silent for 30 min and retries a crashed or killed job up to 3 times. Results are resumable per seed, so a retry continues where the job died. Tested with dummy jobs: retry after exit 3; stall kill twice, then marked failed.

### sim.reset changes no physics value (checked 12/11, `thesis/scripts/simreset_props_diag.py`)
- The runners call `sim.reset()` before every episode. 2709 values were compared after `env.reset()`, after `sim.reset()`, and after a second `sim.reset()` following 200 steps: **0 differ**.
  - Values compared: joint stiffness / damping / armature / friction / limits / max force / max velocity, masses, inertias, COMs, shape materials (static/dynamic friction, restitution), contact/rest offsets, Isaac Lab actuator buffers, USD physics attributes incl. solver iteration counts.
  - Measured values: arm stiffness 2.84 / 103.1, damping 0.40 / 1.30, bottle 0.3 kg, cup 50 kg, bottle shape friction 0.5/0.5, TGS solver, dt 0.02.
- Two training settings the eval might have missed, also checked:
  - Training's `dynamics_json` (tuned joint dynamics) is not used by any eval code, so there's nothing for a reset to lose.
  - Training's `arm_limits_measured.json` equals the eval's baked limits to every digit (margin 0), so the action-to-joint-target mapping is the same.

### Reproducibility (same seed, separate runs)
- S2 (Exp1, Exp1b): bitwise identical across runs and processes, so arms are paired exactly up to the first failure decision (§3 pairing check, 50/50).
- S4 (Exp2): the S4 policy reads the raw contact-force magnitude, whose GPU sum differs in the last float32 digit between runs. Without rounding, the same seed ended differently in 5 runs (1 success / 4 timeouts on seed 200000).
  - All Exp2 arms round that input to 0.1 N (`--cf_quant 0.1`, STATUS decision 25). Two rounded runs were bitwise identical over 7465 steps.

### Same code for every arm (`thesis/scripts/code_hash.py` → `thesis/results/code_hash.json`)
- Each run's config records the repository HEAD at start; HEAD moves with every results/docs commit, so it can't show the code was unchanged.
- The code hash covers only what the runners execute, at that recorded commit: `thesis/src`, `lekiwi_skill2_eval.py`, `lekiwi_skill2_env.py`, `lekiwi_robot_cfg.py`, `diffusion_policy.py`, `skill3_bc_obs.py`, `exec_thr.json`, `exp1b_params.json`, `j1_trigger.json`, `thesis/prompts`. Checkpoints are hashed from disk (sha256).

| runs | code hash | checkpoints (sha256) |
|---|---|---|
| 19 runs: C0–C2 none / GT / Exec, C3 none / GT / Exec, the 6 NoisyGT arms, the C1c calibration rerun, and C0 VLM | `859a49e051` | S2 BC `dp_bc_epoch150.pt` c9ce796fd7, S2 ResiP `resip64%.pt` e060dec68f |
| C0 Fusion, the clean rerun of C0 VLM seed 300033 | `605d4fb989` | same |
| Exp2a (`e2a_s4`) | `605d4fb989` | same + S4 BC `dp_bc_epoch300.pt` 702cd08355 |

- `859a49e051` → `605d4fb989` differs in one file, `thesis/src/rec_s4_runner.py` (the default-off `--s2_delay` / `--s2_arm_noise` flags, added before any Exp2 run). `rec_runner.py` does not import it, so every Exp1 arm ran the same S2 code (checked with `git diff` between the two recorded commits).

- No code file had uncommitted changes. The newest code file is from 12/11 20:55, before the first Exp1 run (22:08), so the commit hash is the code each run executed. Checkpoint files are older than every run.
- Later arms (VLM/Fusion, Exp1b, Exp2) are added by re-running the script.
- **Generated tables include only complete arms** (rows ≥ the config's N, since 12/12 12:35). Before that, `exp1_tables.md` / `exp1_broken.md` could carry a still-running arm. That is how a partial C3 GT count (66 successes of 166 done, rescued 27 / broken 6) reached the 12:29 status report as "33.0%". The final C3 GT is 86/200; seed pairing was re-checked for all 8 condition × arm pairs: identical seed sets, no duplicates, and arm − none = rescued − broken in every pair.

### Recovery mechanics (paper §7; audited 12/11)
- **Nothing is teleported during recovery.** State is set directly only at episode start (seeded init) and, in Exp2, at the GT hand-off cup respawn (paper §4).
- Restart and backtrack act only through `env.step`:
  - arm and gripper by joint targets;
  - base by rate-limited velocity commands.
- Every recovery step counts against the budget (S2: 4200, S4: 6000).
- Restart base controllers see only what the policy observes: S2 the object at obs [21:24] (C2 noise and occlusion included); S4 the cup at S4 obs [21:24]. No GT. (Before 12/11 they read the GT object pose. In C0 this is the same target, and calibration is re-run as `e1cal_c0_gt2`.)
- A restart that has not arrived within 600 steps ends the episode as `recovery_timeout` (a failure).
- **Re-check of the change (C0 GT restart, calibration N=50):** old GT-pose controller 26/50 = 52% vs policy-observation controller (`e1cal_c0_gt2`) 23/50 = 46%. Paired 1 vs 4 discordant, McNemar p = 0.375.
  - Inside the restart window the two differ by at most 5e-4 in the normalized base command (float32 observation vs float64 world-frame math). Arm and gripper commands are identical, every restart arrives in 141 steps, and there are no timeouts.
  - Those tiny differences grow chaotically after the restart (states differ by > 1 mm about 30–200 steps later), so the attempt after a recovery is effectively a re-roll. The 52/46 gap is that re-roll variance, not a controller effect.
  - Main experiments use the new controller. Recovery effects are reported with their re-roll variance in mind (two calibration GT runs: 26 and 23 of 50).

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
| g | Exp1 runner, no-detection arm (one continuous run, budget 4200, the policy may re-try by itself) | held ≥ 200 within budget | **42%** [33, 52] (held ≥ 15: **64%** [54, 73]) | `e1cal_c0_none` |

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
- Running every episode from a fresh `sim.reset()` makes results reproducible and order-independent. It costs another 13 points on held ≥ 200, but not on held ≥ 15 (66 → 62). The 52% without reset was one draw of an order-dependent process. `sim.reset()` changes no physics parameter (§0, 2709 values identical). What carries over without it is the simulator's internal state from the previous episode (solver/contact caches). Why that helps long holds was not investigated.
- The env-count effect (row b → c) is large and statistically confirmed. Every thesis run uses env=1. Its cause (multi-env GPU PhysX) was not investigated.
- Decision: proceed with this S2 policy without retraining (user-approved 12/11). The paper's question doesn't depend on the absolute baseline.

## 2. Exp1 calibration (calibration seeds, no-detection arm)

Strength rule (revised 12/11, STATUS decision 23): pick the strongest queued variant with success ≥ 20%. The condition is kept only if that success is < 35%, i.e. clearly below C0 = 42%. No further calibration after the queued variants.

| condition | setting | N | success (held ≥ 200) | aux: held ≥ 15 | |
|---|---|---|---|---|---|
| C0 | nominal | 100 | 42.0% [32.8, 51.8] | 64.0% |  |
| C1a | obj dist 0.6–1.5 m, heading std 0.6, clip ±1.0 | 50 | 46.0% [33.0, 59.6] | 62.0% |  |
| C1b | dist 0.6–1.8, heading std 1.0, clip ±1.5 | 50 | 38.0% [25.9, 51.8] | 52.0% |  |
| C1c | dist 0.6–1.8, heading std 2.0, clip ±π | 50 | 24.0% [14.3, 37.4] | 46.0% | → **C1** |
| C2a | rel-obs noise σ 0.02, occlusion < 0.15 m | 50 | 32.0% [20.8, 45.8] | 48.0% | → **C2** |
| C2b | σ 0.04, occlusion < 0.20 m | 50 | 6.0% [2.1, 16.2] | 18.0% | too strong |
| C3a | delay 2, arm noise σ 0.02 | 50 | 34.0% [22.4, 47.8] | 58.0% |  |
| C3b | delay 3, arm noise σ 0.02 | 50 | 28.0% [17.5, 41.7] | 48.0% | → **C3** |
| C3c | delay 3, arm noise σ 0.05 | 50 | 14.0% [7.0, 26.2] | 38.0% | too strong |

The held ≥ 15 column is for comparison with training's "64%". Note: training's "held" also required verified grasp, dual contact and EE < 0.10. Here held = eval_s3 good_hold (gripper < 0.65, contact > 0.55, objZ > 0.05), the same signal as the primary metric.

### Exp1b parameters (calibration seeds, GT judge; `thesis/scripts/fit_exp1b_params.py` → `thesis/configs/exp1b_params.json`)
- m (median steps from gripper close to the failure decision) = 51 → backtrack K ∈ {25, 51, 102}, N = 60 each:

| K | success | held ≥ 15 | recoveries | toppled during the recovery motion | mean recovery steps |
|---|---|---|---|---|---|
| **25** | **29/60 = 48.3%** [36.2, 60.7] | 70.0% | 19 | 5 | 26 |
| 51 | 27/60 = 45.0% | 66.7% | 20 | 8 | 52 |
| 102 | 28/60 = 46.7% | 70.0% | 19 | 8 | 99 |

  K = 25 (highest success). The three are within 2 episodes of each other.
  - Backtrack knocks the bottle over more often than restart: 5–8 of ~19 recoveries, vs restart 2 of 15 (`e1cal_c0_gt2`). Reversing the arm passes it close to the bottle.
- **Select r_thr = 0.0416 m** (gripper–object distance in the policy's view; plus |bearing| ≤ 0.5):
  - On the 50 seeds shared with `e1cal_c0_gt2`, 14 first recoveries started from a standing bottle. Restart only: 23/50; backtrack only: 22/50; best select composite: 24/50 (r_thr 0.042–0.089 tie, smallest taken).
  - The fit rests on **one** discordant seed (100044, backtrack succeeded where restart failed). It's the pre-registered procedure, but r_thr is weakly determined.
- Smoke test of select on two calibration seeds: 0.013 m → backtrack, 0.093 m → restart. Both outcomes match the backtrack/restart runs on those seeds.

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
- GT restart rescued 5 of the 13 recoverable ones. Why the other 8 were not rescued:

| reason | n | how the episode ended |
|---|---|---|
| retries used up, bottle still standing | 5 | all lift_drop again; §7 allows 1 retry after a lift drop |
| knocked over by the policy during the retry | 2 | grasp_fail, toppled |
| toppled during the scripted recovery motion | 1 | |

  5 of the 8 end with the bottle still standing, so the recovery-count limit (pre-registered, §7) is the main cap on GT recovery here, not the recovery motion.
- GT arm: 26/50 = 52.0%, broken 0 (exact McNemar 5 vs 0, p = 0.0625 at N = 50).
- The unrecoverable 32% of episodes (16/50) are mostly topples during the grasp attempt itself (grasp_fail toppled 10). Earlier detection can't help those. The policy needs to get better.

Main experiment numbers (test seeds, N = 200) will replace these.

## 5. Exp1 main (test seeds, N = 200 per arm) — filled in as arms finish

Tables: `thesis/results/exp1_tables.md` (generated by `thesis/scripts/make_exp1_tables.py`).

**Statistical tests (all p-values in this file and the thesis):**
- success: two-sided exact McNemar on the discordant pairs, p = min(1, 2 · P(X ≤ min(b, c))) with X ~ Bin(b + c, 1/2) (`analyze_rec.mcnemar_exact`);
- steps: two-sided Wilcoxon signed-rank on paired seeds;
- intervals: 95% Wilson;
- unpaired comparisons (calibration vs test seed sets only): two-sided Fisher exact.

Example: rescued 30 / broken 6 → p = 7.0e-5. A one-sided 3.5e-5 was quoted once in a status message and is not used anywhere.

### Across conditions: what the detection arms break, and where the time goes (`thesis/scripts/analyze_broken.py` → `thesis/results/exp1_broken.md`)
**Rescued vs broken, and what the broken episodes are.**
- rescued = no detection fails, arm succeeds; broken = no detection succeeds, arm fails (same seed).
- Each broken seed is classified from the no-detection trace after the arm's first failure decision; the traces are bitwise equal up to that point.

| cond | arm | rescued | broken | false alarm | policy re-opened and re-grasped | caught without re-opening |
|---|---|---|---|---|---|---|
| C0 | GT | 16 | 11 | 0 | 9 (82%) | 2 |
| C0 | Exec | 15 | 12 | 3 | 7 (58%) | 2 |
| C1 | GT | 18 | 10 | 0 | 9 (90%) | 1 |
| C1 | Exec | 20 | 10 | 0 | 9 (90%) | 1 |
| C2 | GT | 9 | 1 | 0 | 1 | 0 |
| C2 | Exec | 10 | 2 | 2 | 0 | 0 |
| C3 | GT | 30 | 6 | 0 | 5 (83%) | 1 |
| C3 | Exec | 26 | 7 | 2 | 4 (57%) | 1 |

- The offsetting explanation is checked, not assumed. In C0/C1, 82–90% of the GT arm's broken episodes are ones where the no-detection policy, after the decision point, opened the gripper and grasped again by itself and then succeeded; a restart cut that off. In C2 the policy does not do this (1 case), and the gain is significant.
- Exec's "false alarm" here counts only a wrong *first* decision (3 in C0). The main table's "broken by false alarm" (5) also counts a false alarm later in the episode.

**Steps, split by outcome** (no-detection failures counted at the full 4200-step budget):

| cond | arm | successes: n, mean steps to success | failures: n, mean steps used |
|---|---|---|---|
| C0 | none | 83, 495 | 117, 4200 |
| C0 | GT | 88, 517 | 112, 489 |
| C0 | Exec | 86, 508 | 114, 548 |
| C1 | none | 86, 505 | 114, 4200 |
| C1 | GT | 94, 555 | 106, 525 |
| C1 | Exec | 96, 556 | 104, 584 |
| C2 | none | 51, 420 | 149, 4200 |
| C2 | GT | 59, 496 | 141, 486 |
| C2 | Exec | 59, 480 | 141, 537 |
| C3 | none | 62, 457 | 138, 4200 |
| C3 | GT | 86, 618 | 114, 583 |
| C3 | Exec | 81, 582 | 119, 601 |

- **Successes are not faster with detection; they are slightly slower** (C0 495 → 517 steps; a rescued success includes its restart).
- The whole difference in mean steps is **the time to notice a failure and end the episode**: about 490–590 steps instead of the full budget. The no-detection arm is designed to run a failure to the end of its budget, so this is a gain in noticing failure, not in task speed.
- **Early stop of the no-detection arm does not change any result.** To save compute, a no-detection episode stops once the bottle has been tilted past upright < 0.7 and not held for 100 consecutive steps (`toppled_stop`), and it is counted as a failure at the full 4200-step budget. Evidence from the traces (`thesis/data/traces/e1_c*`):
  - No-detection arms (C0–C3, 800 episodes): 516 stops. Of all down-and-unheld spells that ended before the episode did, the longest lasted 55 steps; the 100-step stop window resets if the bottle comes back, so no stopped bottle came back inside it.
  - Detection arms, which keep running after a topple (14 arms, 2756 episodes): 607 episodes had a down-and-unheld spell of ≥ 100 steps, 90 of them traced ≥ 500 more steps. None of these bottles came back above 0.7. One (C2 GT, seed 300097) was gripped while still lying (upright ≤ 0.16) and still ended as a toppled failure.
  - Every success (1052 in the detection arms) began from a bottle that had been down and unheld for at most 5 steps.
  - Note: the success definition (held 200 steps) does not check uprightness. The bottle starts each success hold upright (median 0.997) and then tilts gradually in the grip; the median uprightness over the hold is spread continuously from 0.5 to 1.0 with no gap. A strict-success sensitivity analysis (held 200 + upright ≥ 0.7 for most of the hold, with cutoffs 0.6 and 0.8 as well) is below ("Strict success") and in appendix D-3; the primary metric is unchanged.

**Strict success (sensitivity analysis, primary metric unchanged; `thesis/results/exp1_strict.md`, `thesis/scripts/strict_success.py`).** Strict = held 200 steps and the bottle upright ≥ 0.7 for more than half of those steps. Tilted successes per arm (none / GT / Exec): C0 2/2/2, C1 3/4/4, C2 0/0/0, C3 9/18/19.

| cond | arm vs none | primary: diff, rescued/broken, p | strict 0.7: diff, rescued/broken, p | strict 0.8: diff, p |
|---|---|---|---|---|
| C0 | GT | +2.5, 16/11, 0.44 | +2.5, 16/11, 0.44 | +3.5, 0.23 |
| C0 | Exec | +1.5, 15/12, 0.70 | +1.5, 15/12, 0.70 | +2.5, 0.42 |
| C1 | GT | +4.0, 18/10, 0.19 | +3.5, 17/10, 0.25 | +3.5, 0.25 |
| C1 | Exec | +5.0, 20/10, 0.099 | +4.5, 19/10, 0.14 | +4.0, 0.17 |
| C2 | GT | +4.0, 9/1, 0.021 | +4.0, 9/1, 0.021 | +4.0, 0.021 |
| C2 | Exec | +4.0, 10/2, 0.039 | +4.0, 10/2, 0.039 | +4.0, 0.039 |
| C3 | GT | +12.0, 30/6, 7.0e-5 | +7.5, 21/6, 0.0059 | +3.0, 0.26 |
| C3 | Exec | +9.5, 26/7, 0.0013 | **+4.5, 16/7, 0.093** | +2.5, 0.36 |

- At the 0.7 cutoff the GT conclusions do not change (C2 and C3 significant, C0 and C1 not). **C3 Exec does change: +9.5 → +4.5 pp, p = 0.093, not significant.** C2 is the same under every definition (no tilted successes).
- C3 depends on the cutoff. At 0.7 the GT gain shrinks from +12.0 to +7.5 pp; at 0.8 it is +3.0 pp and not significant (p = 0.26). C3's actuation noise tilts most grasps: at 0.8 only 17% (none) and 20% (GT) of episodes count as strict successes.
- Rescued episodes are tilted more often only in C3: at 0.7, 9 of the 30 GT-rescued successes are tilted vs 9 of 56 seeds where both arms succeed (C0: 0/16 vs 2/72; C1: 1/18 vs 3/76). So in C3 part of the restart gain is re-grasps that hold the bottle tilted.
- **Where in the hold the tilt is.** In C0/C1 the bottle tilts in the middle of the hold (deepest around step 85 of 200, during the lift) and is upright again at its end (end-of-hold uprightness: C0 none 5th percentile 0.94, median 0.99). In C3 it stays tilted more often (median 0.91, 25th percentile 0.78, 5th 0.54). Measured at the end of the hold, i.e. what the next skill receives (variant added after the first strict analysis; table in `exp1_strict.md`):
  - C0, C1, C2: identical to the primary metric at both 0.7 and 0.8.
  - C3 GT: +11.0 pp (27/5, p = 1.1e-4) at 0.7 and **+8.0 pp (20/4, p = 0.0015) at 0.8**.
  - C3 Exec: +8.5 pp (23/6, p = 0.0023) at 0.7 and +5.5 pp (16/5, p = 0.027) at 0.8.
  - So the C3 gain is not significant only under the "upright for most of the hold" definition at 0.8, which also counts a mid-lift swing that recovers; with the end-of-hold definition it stays significant.

### C0, no detection vs GT restart (`e1_c0_none`, `e1_c0_gt`; first-failure split `thesis/results/e1_c0_firstfail.json`)
- Pairing: traces bitwise identical up to the first failure decision in 200/200 pairs (contact force ≤ 4.8e-7 relative). Rendering in the GT arm (images for Exp3) changes nothing.
- **No detection 83/200 = 41.5% [34.9, 48.4] → GT restart 88/200 = 44.0% [37.3, 50.9]**: rescued 16, broken 11, exact McNemar p = 0.44. held ≥ 15: 56.5% → 60.0%.
- **Recoverable at the first failure decision: 54/117 = 46.2% [37.4, 55.2]** (calibration 44.8%). Upper bound 137/200 = 68.5% [61.8, 74.5].
  - The other 63 toppled at the decision (grasp_fail 51, lift_drop 12).
  - The 54 standing ones fell over later in the no-detection run (median 149 steps after the decision).
- GT restart rescued 16 of the 54. The other 38:
  - 19 knocked over by the policy during the retry;
  - 14 toppled within 23 steps of the decision (median 5 steps = 0.2 s). In several the gripper was already 0.27–0.39 m from the bottle, so the dropped bottle was still tipping when J3 judged it standing (upright ≥ 0.7 at that instant). The pre-registered J3 judges at the decision step and is kept.
  - 5 used up their retries (lift_drop again, limit 1).
- The 11 broken episodes are all no-detection successes where the policy re-grasped by itself after a drop, but the retry after the restart failed (6 knocked over, 5 dropped again). In C0 the policy's own continuation is about as good as a restart.
- Steps: terminated episodes saved 3711 steps on average (112 of 200 ended early).

### C0, ExecFeedback restart (`e1_c0_exec`)
- **86/200 = 43.0% [36.3, 49.9]** vs no detection 41.5%: rescued 15, broken 12 (5 of them by a false alarm), exact McNemar p = 0.70. held ≥ 15: 59.0%.
- Jd over all 1907 checks: 10 false alarms on 1746 held checks, 2 misses of 161 drops (balanced accuracy 0.991).
  - Exec has no object-state signal, so J3 = unknown and every failure gets one recovery. 76 episodes end as "toppled during recovery"; most were already lying at the decision (83 of 170 J3 decisions were toppled by GT).
- Steps: 114 episodes ended early, saving 3652 steps on average. GT saved 3711 by stopping toppled episodes at J3; Exec spends one recovery (~142 steps) on them first.

### C0, VLM and Fusion restart (`e1_c0_vlm`, `e1_c0_fusion`; local Qwen3-VL-8B, prompt v12 frozen on dev)
- **VLM 90/200 = 45.0% [38.3, 51.9]**, rescued 19 / broken 12 vs no detection, p = 0.28. **Fusion 90/200 = 45.0% [38.3, 51.9]**, rescued 18 / broken 11, p = 0.26. held ≥ 15: 60% both.
- Against the other judges, same seeds: GT vs VLM 5 / 7 (p = 0.77), GT vs Fusion 4 / 6 (p = 0.75), Exec vs VLM 4 / 8 (p = 0.39), Exec vs Fusion 3 / 7 (p = 0.34), VLM vs Fusion 2 / 2 (192 of 200 episodes end with the same status).
- **So in C0 all four judges are at the GT level, and no judge differs from another.** C0 itself leaves little to recover (GT +2.5, p = 0.44), so C0 cannot separate the judges; VLM/Fusion in C2 (queued) is the harder test.
- Broken episodes: VLM 12 = 6 by a false alarm + 6 re-opened and re-grasped; Fusion 11 = 5 + 6 (Exec 12 = 5 + 7).
- Steps (failures of the no-detection arm at 4200): VLM 523, Fusion 516, GT 501, Exec 531, none 2662.
- **Jd over all checks (closed loop):**

| judge | held checks | false alarms | drops | single-check misses | miss runs, caught at a later check |
|---|---|---|---|---|---|
| Exec | 1746 | 10 | 161 | 2 | — |
| VLM | 1811 | 27 | 176 | 30 | 17 runs: 16 caught (median 10 steps = the next check), 1 never |
| Fusion | 1821 | 21 | 178 | 30 | 17 runs: 16 caught (median 10 steps), 1 never |

  - Fusion sends a Jd check to the VLM only inside the margin of the gripper block signal (±0.03 rad around `jd_block`; `judges.py` Fusion) (232 of 1999 checks); the drops it misses are those inside the margin, where VLM also misses them, so Fusion's misses equal VLM's. Its false alarms (21) are between Exec (10) and VLM (27).
  - In this closed loop the extra VLM errors cost little: a missed drop is caught 10 steps later, and a false alarm breaks a success only when the restart then fails (6 of 27 for VLM).
- **Real judge errors cost less than random ones.** VLM's per-window false-alarm rate (0.10) equals the NoisyGT "false alarms only 0.10" arm (39.0%), yet VLM reaches 45.0%. Where the first false alarm falls (records only):

| arm | false alarms | episodes with one | of those, no-detection successes | first false alarm inside the final 200-step hold of a no-detection success | arm successes among them |
|---|---|---|---|---|---|
| NoisyGT FA 0.1 (`e1_c0_nfa01`) | 23 | 22 | 16 | 16 | 9 |
| NoisyGT FA 0.3 (`e1_c0_nfa03`) | 57 | 50 | 36 | 36 | 9 |
| Exec | 10 | 10 | 6 | 2 | 3 |
| VLM | 27 | 24 | 8 | 0 | 7 |
| Fusion | 21 | 18 | 7 | 0 | 5 |

  - Injected false alarms hit grasps that were about to succeed; VLM false alarms fall on ambiguous moments (re-grasps, partly closed gripper), mostly in episodes that fail anyway. The NoisyGT curve is therefore a pessimistic bound for a real judge with the same error rate.
- **J3 (object state, closed loop):** VLM standing 63 / toppled 3 / unknown 25 of 91 standing; standing 23 / toppled 49 / unknown 11 of 83 toppled. Fusion (J3 = VLM): 65 / 3 / 20 of 88 and 21 / 49 / 12 of 82. A toppled bottle called standing (or unknown) gets one wasted recovery; standing called toppled (3) ends the episode.
- **Cost:** VLM 11.3 calls per episode (2256 calls: Jd 1987, J3 174, J1 95; latency median 0.20 s, p95 0.25 s, 2.4 s of VLM time per episode). Fusion 2.0 calls per episode (404: Jd 232, J3 170, J1 2; median 0.26 s, 0.5 s per episode): **82% fewer calls for the same success.** Wall time per arm: none 48 min, GT 51, Exec 49, VLM 66 (includes the GPU contention minute and one slower start), Fusion 56.
- Seed 300033 of `e1_c0_vlm` was replaced by a clean single-seed rerun (STATUS decision 28): the original episode ran during PhysX GPU kernel failures caused by a concurrent run of mine; its trace differed from the no-detection arm from step 0. Rerun = success at t = 420, trace equal to no detection up to the first decision. All 200 VLM and 200 Fusion episodes now match the no-detection trace bit for bit up to the first decision.

### C1 (= C1c: start distance 0.6–1.8 m, heading error up to ±π), none / GT / ExecFeedback (`e1_c1_*`; split `thesis/results/e1_c1_firstfail.json`)
- Pairing: 200/200 traces bitwise equal up to the first decision (cf rel. diff 5.3e-7); 71/71 no-decision episodes identical.
- no detection **43.0%** [36.3, 49.9]; GT restart **47.0%** [40.2, 53.9] (+4.0, rescued 18 / broken 10, p = 0.19); Exec **48.0%** [41.2, 54.9] (+5.0, rescued 20 / broken 10, none broken by a false alarm, p = 0.099). held ≥ 15: 58 / 64 / 64%.
- Exec Jd false alarms: 8 (6 "early", i.e. the GT drop followed within 20 steps).
- **Calibration C1c (no detection 12/50 = 24%) vs main C1 (86/200 = 43%), checked 12/12:**
  - Same condition: identical arguments (dist 0.6–1.8, heading_std 2.0, clip 3.14) and the same generator (`seeds.draw_s2_init`); only the seed range differs (calibration 100000+, test 300000+).
  - Measured start poses agree: |heading error| median 1.46 vs 1.27 rad, 60% vs 59% of episodes start more than 1 rad off. KS test, calibration vs test: distance p = 0.44, |heading| p = 0.70.
  - Current-code rerun of the 50 calibration seeds (`e1cal_c1c_none_rr`): **12/50 again**; 50/50 records identical; 50/50 traces bitwise equal except the logged contact force (float rounding ≤ 3.3e-7).
  - So the gap is which seeds were drawn, not code or settings. Fisher exact 12/50 vs 86/200: p = 0.015, a rare draw.
  - Main C1 is used as is: the policy is more robust to start-heading error than the calibration sample suggested (C1 ≈ C0). The C1 label in tables means C1c.

- Recoverable at the first failure: **56/114 = 49.1%** [40.1, 58.2] (C0: 46.2%); upper bound 71.0%. Failure type × state: grasp_fail 25 standing / 48 toppled, lift_drop 31 / 10.
- GT rescued 18/56; not rescued: knocked over during a retry 19, retries used up 10, toppled during the recovery motion 9.
- Steps: 539 (GT) and 571 (Exec) vs 2611 with failures at the full budget (Wilcoxon p ≈ 4e-22).

### Repeat variance (작성계획서 "반복 편차"; `thesis/scripts/repeat_variance.py` → `thesis/results/exp1_repeat_variance.md`)
The 200 test seeds are split into 4 blocks of 50 consecutive seeds. The blocks are the same seeds in every arm. Per condition × arm:

| cond | arm | block success (%) | mean | SD (pp) | range (pp) |
|---|---|---|---|---|---|
| C0 | none | 46 / 44 / 26 / 50 | 41.5 | 10.6 | 24 |
| C0 | GT | 42 / 42 / 40 / 52 | 44.0 | 5.4 | 12 |
| C0 | Exec | 40 / 40 / 42 / 50 | 43.0 | 4.8 | 10 |
| C1 | none | 50 / 48 / 40 / 34 | 43.0 | 7.4 | 16 |
| C1 | GT | 50 / 60 / 40 / 38 | 47.0 | 10.1 | 22 |
| C1 | Exec | 50 / 58 / 40 / 44 | 48.0 | 7.8 | 18 |
| C2 | none | 30 / 28 / 26 / 18 | 25.5 | 5.3 | 12 |
| C2 | GT | 34 / 30 / 30 / 24 | 29.5 | 4.1 | 10 |
| C2 | Exec | 32 / 34 / 30 / 22 | 29.5 | 5.3 | 12 |
| C3 | none | 28 / 30 / 20 / 46 | 31.0 | 10.9 | 26 |
| C3 | GT | 44 / 40 / 30 / 58 | 43.0 | 11.6 | 28 |
| C3 | Exec | 42 / 36 / 28 / 56 | 40.5 | 11.8 | 28 |

- **Spread is about what sampling alone gives.** A binomial with p = 0.4, n = 50 has SD 6.9 pp; the block SDs are 4–12 pp.
- **Recovery does not consistently reduce it:**
  - C0: lower with detection (10.6 → 5.4 / 4.8). The hard block 3 goes 26% → 40/42%.
  - C2: slightly lower.
  - C1 and C3: the same or higher.
- **Precision:** with 4 blocks an SD is itself very imprecise (its own relative SE is about 40%). This is reported as description, not as an effect.
- **Reproducibility is a separate item** (§0): the same seed in separate runs gives a bitwise identical result. That reflects the deterministic simulator, not policy stability, so it is not reported as repeat variance.
- **Variation from the seed set:** C1 calibration 24% vs test 43% (§5 C1) is the text example of how much a 50-seed sample can move.

### Would waiting before the restart help? Offline estimate, no new runs (`thesis/scripts/grace_offline.py` → `thesis/results/exp1_grace_offline.json`)
Idea: after a failure decision, wait T steps for the policy to re-grasp by itself, and restart only if it hasn't. The no-detection arm already ran the policy past every decision point, bitwise equal to the detection arm up to it, so the test logs show what waiting would have done.
- **Per seed**, with t1 = the detection arm's first failure decision:
  - no decision → the arm's own outcome;
  - bottle toppled at t1 → failure;
  - otherwise, in the no-detection trace over (t1, t1+T]:
    - held again first → the no-detection arm's final outcome (assumption A);
    - toppled first → failure;
    - still standing → restart at t1+T, scored with that seed's outcome in the detection arm, which restarted at t1 (assumption B: the immediate-restart outcome; restarts are a re-roll, §0).
- **Check:** T = 0 reproduces every arm exactly.
- **Assumption A is pessimistic:** where the no-detection run failed again later, a grace arm would still detect and restart that later failure.

| T (steps) | C0 GT | C0 Exec | C1 GT | C1 Exec | C2 GT | C2 Exec | C3 GT | C3 Exec |
|---|---|---|---|---|---|---|---|---|
| 0 (= arm) | 44.0 | 43.0 | 47.0 | 48.0 | 29.5 | 29.5 | 43.0 | 40.5 |
| 25 | +0.0 | +0.5 | +0.0 | +0.0 | −0.5 | −1.0 | +0.5 | +0.5 |
| 50 | −0.5 | +0.5 | −1.5 | −1.5 | −0.5 | −1.0 | −0.5 | −0.5 |
| 75 | +0.0 | +1.0 | −1.5 | −1.5 | −1.0 | −1.0 | −0.5 | −0.5 |
| 100 | +0.0 | +1.0 | −0.5 | −1.0 | −1.0 | −1.5 | +0.0 | −0.5 |
| 125 | +0.5 | +1.0 | −0.5 | −1.0 | −1.0 | −1.5 | +0.0 | +0.0 |
| 200 / 300 / 500 (GT) | −0.5 / −1.5 / −2.5 | | −1.0 / −3.0 / −3.0 | | | | −2.5 / −6.0 / −8.5 | |

(success %, then change vs the arm in pp; test seeds N = 200)
- **Waiting gives no gain:** at most +1.0 pp at any T, below the +3 pp bar set beforehand, so no grace arm is run.
- **Why:** during the wait, the bottle topples about as often as or more often than it is re-held. At T = 125 in C0 GT, 11 were held again, 22 toppled and 35 still standing, out of 68 standing at the decision.
- Many decisions catch a dropped bottle that is still tipping; this matches the "toppled within 0–23 steps of the decision" group in §5 C0. The re-grasps that a restart cuts off (the broken episodes) mostly happen later than 125 steps, and waiting that long lets more bottles fall. The longer T, the closer the estimate gets to no detection.

### C2 (observation noise + occlusion), none / GT / ExecFeedback (`e1_c2_*`; split `thesis/results/e1_c2_firstfail.json`)
- Pairing: 200/200 traces bitwise equal up to the first decision (cf rel. diff 6.3e-7); 49/49 no-decision episodes identical.
- no detection **25.5%** [20.0, 32.0]; GT restart **29.5%** [23.6, 36.2] (+4.0, rescued 9 / broken 1, **p = 0.022**); Exec **29.5%** (+4.0, rescued 10 / broken 2, both by a false alarm, **p = 0.039**). held ≥ 15: 44 / 48 / 48%.
- **Why C2 differs from C0/C1:** the gain is the same size (+4 pp), but here restarts almost never break a success (1 vs 11 in C0, 10 in C1). In C0/C1 the broken cases are none-arm successes where the policy re-grasped on its own; under noisy, occluded observations it does not, so a restart is the only way back.
- Exec Jd false alarms: 19 (12 "early").
- Recoverable at the first failure: **61/149 = 40.9%** [33.4, 49.0]; upper bound 56.0%. grasp_fail 24 standing / 71 toppled, lift_drop 37 / 17.
- GT rescued only 9/61; not rescued: knocked over during a retry 34, retries used up 14, toppled during the recovery motion 4. The retried policy is still the noisy-observation policy, so most retries fail the same way.
- Steps: 489 (GT) and 520 (Exec) vs 3236 with failures at the full budget.

### C2, VLM and Fusion restart (`e1_c2_vlm`, `e1_c2_fusion`; local Qwen3-VL-8B, prompt v12; finished 12/13 09:06, 0 GPU errors)
| arm | success [95% CI] | Δ vs none | rescued / broken | McNemar p | VLM calls / ep | wall time |
|---|---|---|---|---|---|---|
| none | 25.5% [20.0, 32.0] | — | — | — | — | — |
| GT | 29.5% [23.6, 36.2] | +4.0 | 9 / 1 | 0.021 | — | 41 min |
| Exec | 29.5% [23.6, 36.2] | +4.0 | 10 / 2 | 0.039 | — | 43 min |
| VLM | 29.0% [23.2, 35.6] | +3.5 | 10 / 3 | 0.092 | 8.4 (1676 calls, p50 0.20 s) | 56 min |
| Fusion | 29.5% [23.6, 36.2] | +4.0 | 10 / 2 | 0.039 | **2.7** (548, p50 0.24 s; 67% fewer) | 49 min |

- Pairing: both arms equal `e1_c2_none` bit for bit up to their first decision, 200/200.
- **Under observation noise + occlusion every real judge is at GT level** (29.0–29.5% vs 29.5%), as in C0. Broken episodes: VLM 3 (all false alarms), Fusion 2 (both false alarms).
- Closed-loop Jd decisions (gt × decision): VLM ok→dropped 20 of 1232, dropped→ok 9 of 203; Fusion 18 of 1220 and 9 of 199; Exec 19 of 1251 and 1 of 181. A missed drop is caught at a later check.
- Closed-loop J3 (VLM): standing 89 / toppled 2 / unknown 10 of 101 standing; toppled 83 / standing 26 / unknown 9 of 118 toppled (Fusion: 81/4/8 of 93; 88/20/9 of 117). As in C0, the errors are lying bottles called standing (one wasted recovery each, no success lost).
- Strict success, repeat variance: no change in conclusions (appendix D; tilted successes 0).

### C3 (actuation: delay 3 steps + arm noise σ 0.02), none / GT / ExecFeedback (`e1_c3_*`; split `thesis/results/e1_c3_firstfail.json`)
- Pairing: 200/200 traces bitwise equal up to the first decision (cf rel. diff 6.1e-7); 52/52 no-decision episodes identical.
- no detection **31.0%** [25.0, 37.7]; GT restart **43.0%** [36.3, 49.9] (+12.0, rescued 30 / broken 6, **p = 7.0e-5**); Exec **40.5%** [33.9, 47.4] (+9.5, rescued 26 / broken 7, 3 of them by a false alarm, **p = 0.0013**). held ≥ 15: 50 / 69 / 65%.
- Largest gain of the four conditions, with few broken episodes (6–7 vs 10–12 in C0/C1). 5 of the 6 GT broken episodes are policy re-grasps, as in C0/C1.
- **Recoverable at the first failure: 102/138 = 73.9%** [66.0, 80.5], the highest of all conditions (C0 46%, C1 49%, C2 41%); upper bound 82.0%. Under actuation error the bottle is usually dropped while still standing (grasp_fail 48 standing / 25 toppled, lift_drop 54 / 11).
- GT rescued 30/102; not rescued: retries used up with the bottle standing 35, knocked over during a retry 24, toppled during the recovery motion 13.
- **Caveat (strict success, above):** part of the C3 gain is re-grasps that hold the bottle tilted. With "upright ≥ 0.7 for most of the hold" GT stays significant (+7.5, p = 0.0059) but Exec does not (+4.5, p = 0.093); at 0.8 neither is. With uprightness at the end of the hold both stay significant at 0.7 and 0.8.
- Exec Jd false alarms: 11 (5 early).
- Steps: 598 (GT) and 593 (Exec) vs 3040 with failures at the full budget.
- Waiting before the restart (grace, offline): at most +0.5 pp at T ≤ 125, −8.5 pp at T = 500 (GT); no gain, as in C0–C2.

### C0, NoisyGT: cost of judge errors (`e1_c0_n{sym,fa,miss}{01,03}`; figure `figs/fig2_error_curve`)
Pairs are against the GT arm (same seeds, same budget); "broken by FA" = a GT success lost after a flipped Jd/J1 false alarm.

| mode | p | success | Δ vs GT | rescued / broken (by FA) | McNemar p | Δ vs none |
|---|---|---|---|---|---|---|
| symmetric | 0.1 | 35.5% | −8.5 | 1 / 18 (16) | 7.6e-5 | −6.0 (p 0.058) |
| symmetric | 0.3 | 25.0% | −19.0 | 2 / 40 (31) | 4.1e-10 | −16.5 |
| false alarms only | 0.1 | 39.0% | −5.0 | 2 / 12 (12) | 0.013 | −2.5 |
| false alarms only | 0.3 | 26.0% | −18.0 | 3 / 39 (39) | 5.6e-9 | −15.5 (p 1.5e-5) |
| misses only | 0.1 | 44.0% | 0.0 | 2 / 2 (0) | 1 | +2.5 |
| misses only | 0.3 | 44.0% | 0.0 | 4 / 4 (0) | 1 | +2.5 |

- **False alarms carry almost all the cost; misses cost nothing in success here.** A missed drop leaves the policy to carry on, which in C0 is about as good as a restart (the none vs GT gap is +2.5 pp, n.s.). A false alarm restarts an episode that was going to succeed.
- At p = 0.1 symmetric noise is already below no detection: detection pays only if the false-alarm rate per lift window is well under 0.1.
- ExecFeedback sits at FA 0.04 / miss 0.00 per window and 43.0%, on the GT end of the curve. Misses do cost time: steps used rise from 501 (GT) to 632 (miss 0.3), because missed toppled episodes run on.

### Exp1b: recovery action (backtrack K = 25 / select r = 0.0416 m) vs restart, same judge (`e1b_{c0,c1}_*`, finished 12/13 03:05; `make_exp1_tables.py` → `exp1_tables.md`)
| condition, judge | restart | backtrack (Δ, rescued/broken, p) | select (Δ, rescued/broken, p) |
|---|---|---|---|
| C0, GT | 44.0% | 38.0% (−6.0, 3/15, **0.0075**) | 42.5% (−1.5, 4/7, 0.55) |
| C0, Exec | 43.0% | 36.5% (−6.5, 2/15, **0.0024**) | 39.5% (−3.5, 2/9, 0.065) |
| C1, GT | 47.0% | 40.5% (−6.5, 7/20, **0.019**) | 45.0% (−2.0, 2/6, 0.29) |
| C1, Exec | 48.0% | 41.5% (−6.5, 8/21, **0.024**) | 43.5% (−4.5, 1/10, **0.012**) |

Episodes that end with the bottle lying (upright < 0.7), of 200:

| condition, judge | restart | backtrack | select | no detection |
|---|---|---|---|---|
| C0, GT | 102 | 118 | 108 | 117 |
| C0, Exec | 97 | 115 | 103 | 117 |
| C1, GT | 93 | 110 | 100 | 112 |
| C1, Exec | 89 | 95 | 91 | 112 |

- Pairing: every Exp1b arm equals its condition's no-detection arm bit for bit up to its first decision, 200/200 each (physical trace columns, `cf`/`trig_run` excluded). 0 GPU errors.
- **Restart is the best recovery action.** Backtracking is 6–6.5 points below restart in all four cells (significant in all). Select is 1.5–4.5 points below (significant only in C1 with Exec). Neither alternative rescues more than restart.
- **How backtracking breaks episodes:** with GT, the broken episodes end mostly in `terminated_toppled` (C0 10/15, C1 14/20): the retry after backtracking knocks the bottle over and GT J3 ends the episode. With Exec they end in `exhausted` (C0 13/15, C1 17/21): Exec cannot see a lying bottle (J3 = unknown) and spends the remaining retries. Bottles left lying at the end: backtracking ≈ the no-detection arm (118 vs 117 in C0 GT), restart 15–17 fewer. Backtracking replays the last 25 steps in reverse and retries from next to the bottle; restart backs off and approaches again (mechanism inferred from the rules, not measured separately). In C1 with Exec the topple difference is small (95 vs 89) and most broken episodes are retries used up with the bottle still standing.
- The Exec arms count one recovery on bottles already lying at the decision (C0 62, C1 56–57 per arm; same seeds in every Exec arm), so `toppled_during_recovery` in `exp1_tables.md` is inflated for Exec; the comparison between actions is unaffected.

## 6. Exp3 judge accuracy, offline on test images (frozen prompt v12; `thesis/results/vlm_offline_exp3_*`)

### S2, C0 (images saved by `e1_c0_gt` at its judgment points)
| point | n | VLM (v12) | ExecFeedback (same checks) | Fusion (same checks, margin 0.03) |
|---|---|---|---|---|
| J1 | 95 (1 fail) | bal.acc 1.000 | (recorded in Exp1 arms) | = Exec unless within margin |
| Jd | 301 (170 dropped) | **0.906** (dropped recall 0.912, ok 0.901) | 0.989 | 0.925 |
| J3 | 171 (88 toppled) | **0.777** (standing 0.964, toppled 0.591, unknown 6%) | — (no object-state signal) | = VLM |

- **Sampling caveat for Jd.** Images exist only for the first check of an attempt, GT drops and decisions, so the image set is 56% drops. Over all 1962 Jd checks of the arm, Exec misses 1 of 170 drops and false-alarms on 12 of 1792 held checks, and only 2 of those 12 have images.
  - Fusion is meant to fix exactly those false alarms: they sit inside the margin together with the real drops (block ≈ 0).
  - Estimated over all checks: Exec ≈ 12 false alarms + 1 miss; Fusion ≈ 6 false alarms + 15 misses at single checks. A missed drop is usually caught at the next check 10 steps later.
  - So the image-set Fusion number understates Fusion. Its closed-loop value is measured by `e1_c0_fusion`.
- J3 errors are mostly toppled bottles called standing (27/88), as on dev (bottle behind the lowered arm in the base view). In closed loop that costs a wasted recovery (no success lost). Standing called toppled: 2/84.

### S4, C0 (images saved by `e2a_s4` at its judgment points; queue job `exp3_s4_vlm`, 12/12 21:13, local server via `thesis/scripts/vlm_offline_queued.py`)
| point | n | VLM (v12) | ExecFeedback |
|---|---|---|---|
| J3 after a drop / at the end | 43 (18 toppled) | **0.972** (standing 25/25, toppled 17/18, 1 unknown) | — (no object-state signal) |
| J4 (placed?) | 141 (27 not placed) | **0.865** (placed 100/114 = 0.877, not placed 23/27 = 0.852, unknown 0) | — (unknown by design) |

- Latency p50 0.21–0.24 s. Dev (`e3dev_s4`, 60 episodes) was J4 0.93 (n=40) and J3 12/12; test J4 is lower.
- All 14 "placed called not placed" are in episodes that ended `place_rest`: in closed loop (Exp2b with a VLM J4) each would start an unneeded recovery. All 4 "not placed called placed" are in timeout episodes (the bottle stayed in the gripper near the cup).
- Js/Jd in S4 are trace-based (ExecFeedback vs GT bal.acc 1.000, §4 "Exp2a result"); no VLM images at those checks.
- First attempt of this run (21:10, outside the queue) found no server (all answers unknown); its output was deleted and the job re-run in the queue.

## 4. S4 place: history before Exp2a (lifted hand-off, place_rest = success)

| result | stack | protocol | policy | S4 success |
|---|---|---|---|---|
| "11%" (old manual) | 5.0 | eval_s3 batched path, S2 grip 0.25, delay 0, lifted episodes as denominator; logs lost (paper §3) | deployed 55D BC + ResiP v25 (`resip_final`, iter 83) | 11% (unverifiable) |
| R0-ref | 5.0 | unmodified eval_s3, 100 envs, 100 episodes, round-synchronous hand-off | same | 0/100 [0, 3.7] |
| `s4eval_base_v25` | **6.0.1** | thesis runner, env=1, immediate GT hand-off (hold 200), cup 50 kg, limit 4000, calibration seeds | same | 1/30 = 3.3% |
| `s4eval_bcv4` | **6.0.1** | same as above | **new BC v4** (`thesis_s4bc_v4`, no ResiP; STATUS decision 21) | **23/30 = 76.7%** (paired p = 4.8e-7) |
| `e3dev_s4` | **6.0.1** | `rec_s4_runner` (Exp2 protocol: GT hold 200 hand-off, budget 6000), dev seeds, no rounding | BC v4 | 34/60 = 56.7% [44.1, 68.4] |
| `s4cal_q01` | **6.0.1** | `rec_s4_runner` + contact-force rounding (`--cf_quant 0.1`), the 30 calibration seeds of `s4eval_bcv4` | BC v4 | 20/30 = 66.7% [48.8, 80.8] |
| Exp2a `e2a_s4` | **6.0.1** | `rec_s4_runner` + rounding, test seeds N = 200, budget 6000 | BC v4 | **113/200 = 56.5% [49.6, 63.2]** |
| **deployed baseline `e2a_base_s4`** | **6.0.1** | Exp2a protocol (same runner, rounding, budget 6000, judge none), test seeds 300000–300049 | deployed 55D BC epoch500 + ResiP v25 (`--s4_resip`) | **5/50 = 10.0% [4.3, 21.4]** (BC v4 on the same 50 seeds: 28/50 = 56.0%) |

- The old 11% and the thesis numbers differ in stack, protocol and denominator.
- **Deployed vs thesis S4 policy, Exp2a protocol, same 50 test seeds (`thesis/scripts/compare_s4_baseline.py` → `thesis/results/s4_baseline_compare.json`; user request 12/12): deployed 5/50 = 10.0% [4.3, 21.4], thesis BC v4 28/50 = 56.0% [42.3, 68.8]; thesis only 24, deployed only 1, both 4; exact McNemar p = 1.6e-6.** Same hand-off in every pair: S2 records equal 50/50 and the first S4 trace row (hand-off state) equal 50/50 (all columns but `cf`); the S2 part does not depend on the S4 policy. Deployed statuses: drop 29, timeout 14, place_rest 5, place_open 2 (offline: failures 45, recoverable 27/45; Js/Jd ExecFeedback vs GT bal.acc 1.000). This replaces the calibration-seed comparison (`s4eval_base_v25` 1/30 vs `s4eval_bcv4` 23/30, runner.py) as the thesis's comparison (ch.4 table 4-2); 76.7% stays only in appendix C.
- `s4cal_q01` vs `s4eval_bcv4` on the same 30 seeds: both succeed 15, old only 8, new only 5 (exact McNemar p = 0.58).
  - Per-seed outcomes differ because S2 differs from the first hand-off attempt (attempt counts differ in 10/30 seeds). runner.py computes the seeded initial pose in float32 tensors, `rec_s4_runner` in float64 before casting, so the initial pose differs in the last float32 digit and S2 amplifies it chaotically. Both are draws from the same initial-state distribution.
  - On top of that, runner.py's S4 phase lacked the contact-force rounding (§0, reproducibility).
  - So BC v4's S4 success under the Exp2 protocol is about 57–67%. The 76.7% was one draw (selection stage, appendix C only).

- **Reporting rule (user, 12/12):** the thesis reports S4 performance only from Exp2a (test seeds, N = 200). The 76.7% is a selection-stage number and appears only in appendix C (policy selection record).
- Training data of the retrained S4 BC v4: 60 scripted-expert demos (v4b 40 + v4c 20 with DART-style pauses), 78,832 samples, no augmentation, no ResiP (`thesis/logs/train_s4bc_v4_20261211_133321.log`). The deployed S4 BC's dataset had 710 episodes, of which 18 were real teleoperation (the rest duplicated/boosted; STATUS decision 16).

### Exp2a result (`e2a_s4`, test seeds 300000–300199, N = 200, no detection; finished 12/12 21:10, 0 GPU errors)
`thesis/scripts/judge_s4_offline.py e2a_s4` → `thesis/results/exp2a_s4_judge.json`; `thesis/scripts/s4_handoff_tilt.py e2a_s4` → `thesis/results/e2a_s4_handoff_tilt.{md,json}`.
- Every seed reached S4 (S2 retried until the 200-step hold; S2 attempts 1: 96, 2: 60, 3+: 44).
- **S4 success (place_rest within 6000): 113/200 = 56.5% [49.6, 63.2]**; within 2000: 110 (55.0%), within 3000: 112 (56.0%). Steps of successes: median 1562 [IQR 1470, 1745].
- Status: place_rest 113, drop 43, timeout 37, placed but not at rest 6, released open 1.
- Failure types at the failure moment (87): drop 43 (bottle standing 25, toppled 18), stall while holding 24, other timeout 13 (standing), misplace 7 (standing). **Recoverable (bottle not toppled) 69/87 = 79%.**
- **The step limit does not restrict this result.** Successes within 2000 / 3000 / 6000 steps: 110 / 112 / 113, so a longer single attempt adds almost nothing. Of the 37 timeouts, 24 are the bottle held while the phase stopped advancing (stall) and 13 other (bottle standing, not held); none is a slow success cut off.
- Offline judges on the traces, Js per phase = 2 x the training demos' mean phase duration (A/B/C/D 510/890/1150/90, phases by the runtime latches; STATUS decision 29, appendix C row 18): ExecFeedback vs GT, Js (stall) bal.acc 1.000 (TP 10533, FP 0), Jd (drop) 1.000 (TP 10200, FP 7 of 20251 checks); first-detection latency 0 steps. 55 episodes with a drop before release.
- **Js trigger count, old vs new threshold (offline, `e2a_s4`):** paper.md's single 600 fires in 41 episodes: 15 that succeed later on their own, 24 stalled timeouts, 2 drops. The new per-phase threshold fires in 30: **4 later successes, 24 stalled timeouts (all still caught), 2 drops.** Dev + calibration (`e3dev_s4` + `s4cal_q01`, 90 episodes): 600 → 3 later successes / 6 timeouts; new → 1 / 6.
- Exp2b limits (STATUS decision 29): S4 attempt limit 2630 = 2 x the demos' mean length 1314 (was 2000 = training); in `e2a_s4` 110 successes end by 2000, 1 more by 2630, 2 later.
- Exp2b code: commit `c51f4fa`, code hash `fd70005a9c` (adds default-off `--t_stall_phase`, `--s4_resip` to `rec_s4_runner`, and: the attempt limit after release no longer re-grasps (appendix C row 19); judge none, i.e. Exp2a, does not reach any of these). Pairing check vs `e2a_s4` up to the first recovery: queued runs `e2bchk_gt`, `e2bchk_exec` (8 seeds) + `thesis/scripts/pair_check_s4.py`, before Exp2b starts.
- Hand-off uprightness (first S4 trace row): median 0.989, 5th percentile 0.929. ≥ 0.9: 111/194 = 57.2%; 0.8–0.9: 2/3; < 0.8: 0/3 (Fisher upright vs tilted p = 0.081). Only 3 tilted hand-offs, so the tilt question goes to `e2t_s4_tilt` (**exploratory**: only 29 tilted seeds available).
- Same level as dev (`e3dev_s4` 56.7%, no rounding) and below the calibration draw (`s4cal_q01` 66.7%, 30 seeds; CIs overlap).

### Exp2b result, GT judge (`e2b_s4_gt`, same 200 test seeds, detection + recovery; finished 12/13 13:37, 0 GPU errors, 4.5 h)
`thesis/scripts/analyze_exp2b.py` → `thesis/results/exp2b_s4.{md,json}`. Pairing: `pair_check_s4.py e2b_s4_gt --ref e2a_s4` 200/200 identical up to the first recovery.
- **S4 success 129/200 = 64.5% [57.7, 70.8] vs none 56.5%: +8.0 pp, rescued 17 / broken 1, exact McNemar p = 1.5e-4.**
- Rescued by Exp2a failure type: drop with bottle standing 7/25, drop with bottle toppled 1/18, stall while holding 4/24, other timeout 3/13, misplace 2/7. Recoverable failures (bottle not toppled) rescued 16/69 = 23%.
- How the 17 were rescued (first recovery): re-grasp after a drop (S2 restart) 10, S4 restart after a stall 6, re-grasp after a misplace 1. Rescued successes come late in the episode (total S4 step 2076–5327, median 3176; 10 of 17 after step 2630): a second attempt needs the episode budget of 6000 (the 2630 limit is per attempt and restarts with each attempt).
- Broken 1 (300037): Js fired in phase B at step 1081 (threshold 890) in an episode that Exp2a finished at 1587; the restarted attempts never succeeded (exhausted). This is one of the 4 "later successes" the offline count predicted for the new threshold.
- Recoveries in 79 episodes (20 end in success): S2 re-grasp after drop 51, after misplace 4; S4 restart after stall 59, after re-grasp 22. Attempt limit after release: 2 `released_continue`, 0 `limit_free`.
- Failure statuses (71): exhausted 24, re-grasp toppled the bottle 21, toppled at the drop (terminated) 11, re-grasp failed 7, toppled during recovery 5, other 3. **The main loss is the re-grasp itself: 21 + 5 episodes end with the bottle knocked over during S2 re-grasp/recovery**, as in Exp1 (S2 restart topples).
- Time: steps per episode mean 1989 vs 2351 (−15%); failed episodes 2143 vs 3246 steps (−34%; early termination on toppled bottles and exhausted attempts instead of running to 6000). Successes median 1312 vs 1262 steps.
- GT decisions: Js 78, Jd 64, J3 71 (standing 60, toppled 11), J4 136 (placed 129, not placed 7).

### Exp2b result, ExecFeedback judge (`e2b_s4_exec`; finished 12/13 18:21, 0 GPU errors, 4.7 h; last queued run)
Pairing: `pair_check_s4.py e2b_s4_exec --ref e2a_s4` 200/200 identical up to the first recovery.
- **S4 success 126/200 = 63.0% [56.1, 69.4] vs none 56.5%: +6.5 pp, rescued 14 / broken 1, exact McNemar p = 0.00098.** Exec vs GT arm: GT only 3, Exec only 0, p = 0.25.
- Rescued by Exp2a failure type: drop standing 6/25, drop toppled 1/18, stall 4/24, other timeout 2/13, misplace 1/7. Broken: the same seed as GT (300037, Js restart before a late success).
- **Why Exec is 3 below GT** (the 3 GT-only seeds): 2 are misplacements (300065, 300089): GT's J4 says not placed and re-grasps; Exec's J4 is unknown by design (no object-state signal, `rec_s4_runner.py` J4 handling: only `not_placed` fails), so the episode runs to the budget (`budget_timeout`). 1 (300186) is a Jd false alarm (block 0.0018, threshold margin) that started a recovery the GT arm did not need.
- Exec decisions vs GT: Js 77/78 (1 stall called ok), Jd 56 true drops, **8 false alarms** (block 0.001–0.009, at the threshold; in 6 of them the bottle drops in Exp2a, i.e. an early call of an imminent drop), J3 unknown 64/64, J4 unknown 133/133.
- Without J3, Exec re-grasps bottles that are lying: 12 `toppled_during_recovery` vs 5 in GT; 8 of the 12 are episodes GT ends at once as `terminated_toppled`. This costs time, not successes (all are failures in both arms). Same for J4: 9 `released_continue` events (GT 2), 8 of them in budget-limited failures.
- Time: steps per episode mean 2133 vs none 2351 (−9%; GT −15%).
- **Reading:** trace-based detection alone (Js, Jd) gets most of the GT gain in S4 (+6.5 of +8.0 pp). The remainder needs an object-state judgment after release (J4) and after a drop (J3), which ExecFeedback cannot provide; the S4 VLM is J3 0.972 and J4 0.865 offline (§6 "S4, C0"), not run in closed loop (Exp2b VLM/Fusion arms were not planned in the time left).

### Tilt experiment `e2t_s4_tilt` (**exploratory**; 76 test seeds from `select_tilt_seeds.py`, S2 under C3 = delay 3 + arm noise 0.02, S4 under C0; finished 12/13 07:20, 0 GPU errors)
`thesis/scripts/s4_handoff_tilt.py e2t_s4_tilt` → `thesis/results/e2t_s4_tilt_handoff_tilt.{md,json}`.
- S4 success 4/76 = 5.3% (status: drop 49, timeout 17, place_rest 4, place_open 3, place 2, place_then_topple 1). Same seeds with the C0 hand-off (`e2a_s4`): 44/76.
- By hand-off uprightness: ≥ 0.9: 1/29, 0.8–0.9: 0/21, 0.7–0.8: 3/14, < 0.7: 0/12 (upright ≥ 0.8 vs tilted: 1/50 vs 3/26, Fisher p = 0.11). **No tilt gradient: upright hand-offs fail as often as tilted ones.**
- The C3 hand-off differs in more than tilt (medians, C3 vs C0 on the same seeds): bottle height 0.369 vs 0.242 m, gripper opening 0.383 vs 0.277, uprightness 0.846 vs 0.987. Drops come early in S4 (first unheld step median 122). Within the same gripper-opening band the C3 hand-offs still fail (0.30–0.35: 0/10 vs 30/46), so no single hand-off variable explains it.
- S4 itself runs with delay 1 and no arm noise (`set_delay(args.delay)` at the hand-off shrinks the env's delay buffer to 1; the buffer length is the delay, `lekiwi_skill2_eval.py:1617-1620`; noise is applied only in the S2 loop).
- **Reading:** the tilt effect cannot be isolated with this design. What the run does show: a hand-off produced by a disturbed S2 (held higher, looser, often tilted) is outside what the S4 policy handles (5% vs 58% on the same seeds). Report as exploratory evidence that S4 depends on a nominal hand-off state, not as a tilt threshold.

## 4b. S3 carry: retrained carry BC v2 vs deployed carry policy (calibration seeds 100000–100039, records `carry_eval_base`, `carry_eval_bcv2`)
Protocol (both runs): S2 hand-off (hold 400), then 6 seeded 300-step direction segments (forward / backward / left / right translation, turn left / right) with the direction given as a command; carry_ok = no drop over all 1800 steps. 6.0.1, env = 1, sim.reset per attempt.

| policy | training data | carry_ok |
|---|---|---|
| deployed carry BC v4 + ResiP v6 | `collect_carry.py` demos (gripper target = measured hand-off position, velocity steps 0 → 0.35 m/s) + ResiP | **20/40 = 50.0%** [35.2, 64.8] |
| carry BC v2 (retrained) | 26 hold-expert demos (S2 joint targets kept, rate-limited base), **46,800 samples**, no augmentation, no ResiP (`thesis/logs/train_carrybc_v2_20261211_065417.log`) | **34/40 = 85.0%** [70.9, 92.9] |

- Paired on the same 40 seeds: new only 15, old only 1, exact McNemar **p = 0.0005**. (STATUS decision 21 reported 19/38 vs 32/38, p = 0.001, while the runs were still going; the 40-seed numbers replace it.)

**Measured motion** (`thesis/scripts/carry_speed_compare.py` → `thesis/results/carry_speed_compare.md`; steps before a drop only; per-segment totals over full segments):

| policy | translation: mean speed (m/s) | translation: distance per segment (m) | turn: mean yaw rate (rad/s) | turn: rotation per segment (rad) | drops in translation / turn segments |
|---|---|---|---|---|---|
| deployed BC v4 + ResiP v6 | 0.230 | 2.76 | 0.739 | 8.50 | 15 / 5 |
| carry BC v2 | 0.264 | 3.19 | 0.396 | 4.60 | 3 / 3 |

- **Caveat: the retrained policy turns about half as fast** (0.40 vs 0.74 rad/s measured; its demos used a 0.2 turn action vs 0.33 for the deployed policy's demos). Turning more slowly may make slips less likely, so part of the gain can come from the slower turn rather than from better grasp keeping.
- **What the records say about that:** most of the deployed policy's drops happen in translation segments (15 of 20), where the retrained policy is not slower but 15% faster (0.264 vs 0.230 m/s). Slower turning can account at most for the turn-segment drops (5 → 3). The drops are slow slips over hundreds of steps (STATUS decision 17), so a slip that starts in a turn can end in a later translation segment; this split is therefore a rough attribution, not a test.
- A matched-speed comparison (same turn rate for both policies) would separate the two; it was not run.
