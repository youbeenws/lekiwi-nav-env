# thesis STATUS

## Decisions needed from the user
- None open (2026-12-11 17:00). Answered by the user on 12/11 (feedback relayed in chat):
  - **S2 at 42% without retraining: approved.** Required: a per-setting table explaining training "64%" vs 42%, built from existing results → `thesis/RESULTS.md` §1 (no new runs needed).
  - **No A100 rental: approved.** Record the VLM model, precision and temperature → RESULTS.md §0 (Qwen3-VL-8B-Instruct, bf16, greedy = temperature 0). Exp3 runs offline on saved images.
- None open. (Resolved: GUI crash → 6.0.1 stack, decision 14. The §12 S2 17% item was the 100-env protocol; env=1 gives 52% on 6.0.1.)
- **User directive 2026-12-11 (overrides the Phase 0/1 validation order):** stop validation, first improve S3 (carry) and S4 (place) success; S2 light tuning only. Thorough over fast. See decision 16.

## Decision log (paper.md §3)
1. Robot contact prim path. The local `~/lekiwi/lekiwi_robot.usd` has default prim `/LeKiwi` with its bodies directly underneath. So every run uses `--gripper_contact_prim_path "/World/envs/env_.*/Robot/Moving_Jaw_08d_v1"`. The server default, `.../Robot/LeKiwi/...`, crashes the contact sensor here. Whether this USD is physically identical to the one used for server training can't be checked; R0 vs. the existing 11% and the S2 64% will indirectly test it.
2. S4 success definition. The primary metric is `eval_s3` status `place_rest`: placed, released, then arm at rest with the gripper closed. That is the definition behind the previously recorded "e2e 6% (v24) / 11% (v25)". `placed_ok` (place | place_open | place_rest) and the rest of the funnel are recorded alongside.
3. S2 attempt limit (nominal). S2 training was 700-step episodes (num_env_steps=700, warmup 0, full reset every iteration). Combined training fails an attempt if objZ < 0.04 at step 700. Nominal rule:
   - fail on topple (objZ < 0.026 after step 20)
   - fail at step 700 if objZ < 0.04
   - maximum 900 steps (700 plus 200 to finish the hold)

   R0 keeps the `eval_s3` rule (800 steps, topple only).
4. Cup mass. Training used 50 kg (`train_resip.py:310`); `eval_s3` uses the default 0.54 kg. Nominal (R5) uses 50; R0–R2 use 0.54.
5. Hand-off timing. `eval_s3` keeps a lifted env running the S2 policy until the slowest env in its round finishes S2 (round-synchronous). Training hands off as soon as the hold reaches 200. R0–R2 reproduce `eval_s3`'s round-synchronous scheme; R5 and later use the training-style immediate hand-off.
6. Cup during S2. The env spawns the reset-time cup relative to `env_origins`, but robot and object are placed in the local frame without the origin offset. So in more than 98% of training/eval episodes the cup is far from the robot during S2. In the seeded runner the cup is parked far away during S2 (it no longer depends on the env slot, which keeps episodes paired).
7. Seeds. Calibration = 100000+i, dev = 200000+i, test = 300000+i. Initial conditions and DP noise are drawn from `(episode seed, attempt, skill)`.
8. Env auto-reset (fell/oob) is detected and the episode marked invalid (`eval_s3` doesn't detect it).
9. Rows of envs that have finished S4 in rounds mode get action 0 (`eval_s3`: `action[done]=0`). Auto-resets during S4 are recorded as `env_reset`.
10. Isaac Sim `app.close()` hangs, so the runner calls `os._exit(0)` after flushing its results (results are written per episode, so nothing is lost).
12. **User rules (2026-12-10):**
    - **Eval with num_envs=1, repeated many times.** Many envs lower success rates.
    - **Eval step limits are at least 2x training.**
    - **Check each skill's env/eval code separately** against the manual.

    Notes from checking:
    - `eval_resip` (S2) hardcodes env=1, uses 6000 steps / 240 s, and its success check is effectively disabled (grasp_success_height=1.0), so it's for visual checks.
    - `eval_s3` has a separate sequential path for num_envs=1 (L1061-). The manual command uses `--num_envs 1`, so the existing 11% came from this path. R0-ref (batched, 100 envs) was a different protocol.
    - Mechanism confirmed in the batched path: lifted envs keep running the S2 policy until the round ends, and objects drop meanwhile (37 of 92 lifted). The single-env path hands off immediately.
    - The runner gets `--s2_limit_mult`.
13. **S4 phase-latch source = `eval_s3` batched path (train mirror); env=1 is met by running the runner with num_envs=1 (2026-12-11).**
    - `eval_s3`'s num_envs=1 path (L1320–1355) still has the old latches: B→C = grip>0.60 for 5 steps; C→D = grip≥0.95 & !holding for 3 steps; no A→B 300-step fallback.
    - The v21 (`2954e9d`, `a534884`) and v25 (`4ec9d50`) "train mirror" latches are only in `run_batch_eval()`: B→C = lowered-complete (holding & closed & h<0.058 & sdxy<0.25); C→D = rest<0.70 & grip<0.05; plus the near_ct≥300 fallback. v25's eval hunks are all at L287–689.
    - So the v25 S4 figure of 11% (memory skill3_resip: deterministic, 64 eps, S3-conditional) came from the batched path. Running `eval_s3 --num_envs 1` would use latches that differ from training.
    - Runner S4 = batched train-mirror latches (line-for-line match) + immediate hand-off per env (no round-wait). Running it with num_envs=1 satisfies both the user's env=1 rule and training fidelity.
11. Training-comparison fields added to the S2 record: `max_hold_run` (longest consecutive eval_s3 good_hold) and `max_grasp_run` (longest consecutive `env.object_grasped & objZ>0.05`).

15. **Episode order-dependence fixed with a per-attempt `env.sim.reset()` (2026-12-11, num_envs=1 only).** PhysX internal state carried over between episodes in one process: the same seed succeeded as the 1st episode and toppled as the 4th (first divergence = object pose at step 4). Contact purge and `enable_enhanced_determinism` did not help. `sim.reset()` before `_reset_idx` (~0.35 s) makes episodes bitwise identical regardless of order (407/407 and 728/728 steps). GPU load does not change results; only order did. Throughput: ~36 steps/s single process, parallel processes share it (no gain). CPU PhysX (`--sim_device cpu`) is broken here (objZ stuck at 0.02, topple at step 22) → rejected.
16. **Skill improvement plan (user directive 2026-12-11).** Evidence and plan:
    - S4 data: `combined_skill3_55d_final.hdf5` has 710 eps but only 18 true full teleop episodes (duplicated/boosted). Start grip 0.46 vs the real S2 hand-off ~0.27; base commands saturated at ±1; demo retract flag (obs 54) turns on at release while the runtime latch turns it on only after rest+close.
    - Plan: scripted privileged place expert from the real S2 hand-off (`thesis/src/place_expert.py`, waypoints = medians of the 18 teleop demos, `thesis/skills/place_waypoints.json`) → record runtime-latch-consistent 55D demos → retrain the 55D BC (no augmentation, memory rule) → env=1 eval → optionally ResiP on 6.0.1.
    - Expert findings: env wz command sign is opposite to the measured yaw rate (corr −0.5..−0.9); bottle tilt in the arm plane during lowering ≈ 0.53·arm1 + 0.21·arm2 + 0.59·arm3 (R² 0.70) → arm3 tilt feedback; the runtime release latch needs "held & objZ<0.058 for 5 steps", so the expert sets down and holds 25 steps before opening.
    - S3 carry: deployed BC v4 learned from `collect_carry.py` demos whose gripper target = measured position at hand-off (looser than the S2 target, no squeeze) and velocity steps (0 → 0.35 m/s). The carry ResiP training loop (`main_carry`) overrides the arm and has base scale 0, so the residual had no effect on the env during training. New runner mode `s2carry` (6 direction segments × 300 steps, seeded order) + `thesis/src/carry_expert.py` (S2 joint targets held, rate-limited base).

17. **Skill-improvement results so far (2026-12-11, 6.0.1, env=1 unless noted).**
    - S4 baseline (deployed 55D BC + v25 ResiP, R6 partial): place_rest 0/27, placed_ok 3/27.
    - Place expert iterations (calibration seeds): v2 NaN fix → v3 yaw sign fix (placed_ok 1/8) → v4 tilt feedback (placed_ok 10/11, but release latch never fired: bottle left 3 cm above floor) → v7 GT set-down (arm1 descent until objZ<0.040, then open): place_rest 2/2.
    - Grip squeeze (target tighter than S2 target) is harmful: paired test on early-drop seeds 100006/100003, squeeze 0.2–0.3 drops at S4 step 11 (jaw pushes the bottle out). Squeeze 0 kept. Remaining expert failures = marginal S2 grasps that slip within ~30–130 steps of approach (bottle held at an edge after a wild lift); these are hand-off quality failures (recovery scope), not expert faults.
    - Demo collection (`demo_place_v1`, split demo = 400000+i, 8→24 envs, stop 40 steps after rest): 9/16 place_rest at 8 envs (more early drops than env=1: env-count effect). Only place_rest episodes are saved.
    - Note: `place_open` can be scored when a bottle dropped during approach lands upright next to the cup (inherited eval_s3 latch semantics); primary metric place_rest requires the held-lowered latch and is not affected.
    - S3 carry baseline (deployed BC v4 + ResiP v6, 6 seeded 300-step direction segments): carry_ok 10/17 = 59% [36, 78]. All drops are slow slips (EE–object distance 0.015→0.04 m, contact force 16→0 over hundreds of steps). The carry BC raises the gripper target from the S2 value (~0.19) to ~0.26 (it learned the measured hand-off position from collect_carry demos).

18. **Expert/demos/BC iterations (2026-12-11 night, autonomous).**
    - Place expert: velocity-continuous lowering path (one global smoothstep; per-segment smoothstep left static states at waypoints and the BC stalled there), weak base station-keeping during lowering (zero base command drifted the base 0.02–0.04 rad/s, bottle landed 0.189 m from the cup at seed 402011), retract first backs up along the last lowering segments (a direct retract or a 0.35 rad lift rotated the open jaw through the bottle: topples at 402004/402033; verified clean lift of 6 cm with upright 1.00).
    - `demo_place_v2` (N=1, demo seeds 402000+): 36/48 place_rest overall (75%), 28 consistent-version demos (seed ≥ 402012, after station-keeping) = 37k samples. Expert failures: drops after marginal S2 grasps (8), topples during retract before the fix (2), timeout (1).
    - **S4 BC on v2 demos (55D, 300 ep, no augmentation): 0/2 on calibration seeds, both timeouts.** Teacher-forced on demos it fits the set-down (arm MAE 0.003), so this is a closed-loop distribution shift: the BC stops its approach 3–6 cm off the cup target in +x and starts lowering early; demos only lower from within 1.2 cm of one target. In that state arm1 stalls at ~3.0 (demo set-down ends at ~3.3) with the bottle 4–5 cm above the floor; arm1 drops further whenever the cup x error grows (k2000: x 0.10 → arm1 2.8). Also +x offsets beyond ~+0.02 are infeasible for placement: the bottle always lands at body (−0.103, 0.328), so the cup must stay within 0.18 m of that point (v3 seed 404000 placed at 0.188 m with a +5 cm target offset).
    - **v3 demos:** seeded per-episode approach-target jitter x ∈ [−0.035, +0.015], y ∈ [−0.03, +0.03] (`--expert_target_jitter`), station-keeping holds the pose reached when lowering starts. Labels stay clean expert actions; this widens the demonstration start states (not obs-noise augmentation, which the memory rule bans). v2 + v3 demos will be combined.
    - S3 carry: hold expert (S2 joint targets kept, rate-limited base, turn 0.2) → `demo_carry_v2` 26/30 carry_ok (drops = slow slips from weak hand-offs) → carry BC v2 (39D, 300 ep, 47k samples, no ResiP).

19. **S4 BC v3 and the v4 expert (2026-12-11 morning).**
    - S4 BC v3 (v2 28 + v3 16 demos, 58.5k samples): calibration 100000 **place_rest** (v2 BC timed out there), 100001 timeout, 100002 timeout, 100003 drop (S2 hand-off slip at step 141). The approach now waits for the base to settle (lowering starts at k≈450 vs k≈150 for v2).
    - Remaining failure = **set-down stall**, isolated at 100002: cup in distribution (0.049, 0.375), base still, yet the BC holds arm1 at 3.01 with the bottle 3.5 cm above the floor for 3500 steps. Cause: the expert's set-down label was a 0.003 rad/step arm1 ramp, i.e. relative to the observed arm angle "hold + a tiny lead"; any small negative BC bias cancels it. The lowering smoothstep also ended in a near-static state just before the set-down. (At 100001 the BC also orbited the base around the cup, yaw −1.44 → −0.27 rad over 2000 steps.)
    - **v4 expert:** set-down commands arm1 = measured arm1 + 0.15 rad until touch, then freezes (arm drives are soft, stiffness ≤ 1.8, so the press is ~1 N); lowering eases in and ends at full speed (no static state before the set-down); the open trigger also counts arm1 at its limit (at 407000 the bottle hung 1 cm above the floor at the limit and opened only on the 200-step timer). Checked: set-down → open in ~35 steps, objz 0.033 at open, upright ≥ 0.98.
    - S3 carry, extended paired eval (40 seeds): deployed BC v4 + ResiP v6 = 20/40 (50%); first 17 seeds: v4+v6 10/17 vs carry BC v2 16/17 (exact McNemar p = 0.07); extension of BC v2 to 40 seeds pending. Note: carry BC v2 learned a 0.2 turn action (0.6 rad/s) vs 0.33 in the old demos.

20. **v4b/v4c place demos, carry 40-seed result (2026-12-11 midday).**
    - Lead-over-measured set-down rejected: the target jumped by gravity sag (0.066) + lead → bottle slammed down at ~1.2 m/s for every lead tested (0.08–0.15). **v4b:** ease-in lowering ending at full speed, then arm1 continues at max(terminal velocity, 0.004 rad/step) until touch or the action-range cap (the action mapping's limit, not the joint soft limit), open 10 steps after. Seeds 408000/2/3: 3/3 place_rest, descent ~6 cm/s, static arm runs ≤ 18 steps. Collection `demo_place_v4b`: 40 demos (78% place_rest).
    - Interim BC on 20 v4b demos: 100001 and 100002 **place_rest** (every earlier BC timed out there); 100000/100004 still stall (BC arm reaches farther out than the demos, bottle at body y ≈ 0.375 vs 0.33, slows with the bottle 3–5 cm up: a static state absent from the demos).
    - **v4c (DART-style pauses):** up to 3 seeded 6–12 step pauses on the last lowering segment / pre-touch set-down, ≥ 40 steps apart, only with objZ > 0.055; the executed arm target freezes while the expert clock runs; demos record the expert's own action (`expert.last_label`). Real simulator states with clean expert labels, not obs-noise augmentation. Catch-up ≤ 0.04 rad, upright ≥ 0.996. 20 demos (77% place_rest). Remaining expert failures: S2 hand-off slips during approach; base yaw drift while arm0 swings out (bottle landed 0.192 m from the cup, 412006).
    - Final S4 BC v4 = v4b 40 + v4c 20 (78.8k samples, 300 ep, no augmentation, no ResiP).
    - S4 baseline (deployed 55D BC + ResiP v25), calibration 100000–100029: **place_rest 1/30**, placed_ok 2/30 (drop 18, timeout 10).
    - **S3 carry, 38 paired seeds: deployed v4+v6 19/38 (50%) → carry BC v2 32/38 (84%), discordant 14 vs 1, exact McNemar p = 0.001.**

21. **Skill-improvement results (2026-12-11 14:34, 6.0.1, env=1, sim.reset per attempt, paired seeds, exact McNemar).**

    | skill | deployed | new | paired |
    |---|---|---|---|
    | S4 place (S2→S4, calibration 100000–100029, place_rest) | 55D BC + ResiP v25: **1/30 = 3.3%** [0.6, 16.7] | S4 BC v4 (v4b+v4c expert demos, no ResiP): **23/30 = 76.7%** [59.1, 88.2] | 22 vs 0, p = 4.8e-7 |
    | S3 carry (S2→carry, 6×300-step directions, 38 common seeds) | carry BC v4 + ResiP v6: **19/38 = 50%** | carry BC v2 (hold-expert demos, no ResiP): **32/38 = 84%** | 14 vs 1, p = 0.001 |

    - S4 BC v4 failures (7): 4 drops within 37–193 steps of the hand-off (S2 grasp slips, baseline also dropped on all 4), 3 timeouts (baseline also failed all 3): 100012 released 0.20 m from the cup (outside the 0.18 radius; the BC then hovered half-retracted, an out-of-distribution state), 100015 arm1 at its cap with the bottle 1.3 cm up and the gripper never opened (the demos' 10-step static wait before opening is still an ambiguous label), plus one more. Follow-ups: open immediately at the cap; stronger base station-keeping during lowering.
    - Checkpoints: `checkpoints/thesis_s4bc_v4/dp_bc_epoch300.pt` (S4), `checkpoints/thesis_carrybc_v2/dp_bc_epoch300.pt` (carry). Results: `thesis/results/s4eval_{base_v25,bcv4}.jsonl`, `thesis/results/carry_eval_{base,bcv2}.jsonl` (carry_eval_base: first 17 seeds from `thesis/data/diag/carry_base_bcresip`, same protocol).
    - Carry BC v2 turns at 0.2 action (0.6 rad/s) vs 0.33 for the deployed BC (its demos' turn rate); the carry_ok comparison is otherwise the same protocol.

22. **Exp1/1b design details (2026-12-11 15:10, `thesis/src/rec_runner.py`, `judges.py`).** Filled in per the paper's principles (training conditions first, same conditions for every arm, no GT help for the no-detection arm).
    - **Runner.** num_envs=1, sequential (user rule, decision 12), so the vectorized per-env structure of §9 isn't needed. Bitwise deterministic: the same seed repeats exactly across runs and processes, so arms are paired up to the first intervention. Not bitwise equal to `runner.py` (1e-7 float differences grow chaotically). So the Exp1 baseline is the rec_runner `none` arm, not R4.
    - **Budget.** Attempt limit 1400 (= 2 × training 700, user rule), total budget 4200 (1 attempt + 2 retries) for every arm, including the steps scripted recovery uses. Primary metric for every arm: GT eval_s3 good_hold for 200 consecutive steps within the budget.
    - **No-detection arm.** The policy runs for the whole budget (it may re-grasp by itself). Computational shortcut: stop once the object has lain toppled (upright < 0.7, not held) for 100 steps (outcome fixed). `runner.py`'s topple rule (objZ < 0.026) is NOT used: seed 100004 went below 0.026 at step 288 and the policy still succeeded at step 581.
    - **J1 trigger (non-GT).**
      - Fires when the gripper is measured closed (< 0.65, counted only after it has opened; the reset pose has it at 0 rad) and the arm is within 0.15 rad (L∞) of the lift pose with max |finite-difference joint velocity| < 0.5 rad/s for 5 steps. Otherwise it fires at the attempt limit.
      - The lift pose is the median arm pose over hold-run ≥ 180 steps in successful calibration attempts: [-0.022, -0.193, 0.274, -1.408, -0.045]. The S2 policy lifts for ~150–180 steps after grasping, so earlier hold steps are mid-motion.
      - On calibration it fires while holding, before GT success, in 35/39 successful attempts (median 156 steps after the first hold).
    - **Jd over the whole lift phase.**
      - Every 10 steps once the gripper has been measured closed for ≥ 30 steps, until it re-opens. Question: "is the object out of the gripper now?" GT = good_hold off ≥ 5 steps.
      - Why: 30 of 37 calibration lift drops are still standing 30 steps after the hold breaks and topple later. A Jd that only starts after J1 would judge them at the attempt limit, when they are already down.
      - Failure type comes from GT history: lift_drop if held earlier in the attempt, else grasp_fail; a judge failure while GT still holds = false_alarm.
    - **J3.** GT upright ≥ 0.7 = standing. ExecFeedback → "unknown" (recover once, §7 table).
    - **Recovery limits (§7 table).** grasp_fail / J1 fail + standing → 2. lift_drop + standing → 1. unknown → 1. toppled → terminate. Toppled after a recovery → "toppled_during_recovery".
    - **NoisyGT.**
      - J1: one flip per decision.
      - Jd: noise drawn once per lift window. A false alarm falls on one of the first 15 checks w.p. p; a real drop is missed for the whole window w.p. p. A per-check flip would make the false-alarm rate grow with the number of checks.
      - J3 flips only in sym mode (fa/miss keep J3 = GT).
    - **ExecFeedback thresholds** (calibration p0_s2_c0_cal, `thesis/configs/exec_thr.json`). block = mean over 5 steps of (measured − commanded gripper angle): the jaw is held open by the bottle.
      - J1 held iff block > 0.0066 (bal. acc 1.000, n=100).
      - Jd dropped iff block < 0.0093 (bal. acc 0.988, n=1455).
      - Contact force is not needed (kept as an optional auxiliary gate).
    - **Restart (scripted).** Gripper opens to 1.2 rad; the arm interpolates to the S2 reset pose (all zeros) over 80 steps while the base drives (rate-limited P control on the GT object position, like the GT commander) to 1.0 m from the object along the current object→robot ray, facing it with a seeded heading error N(0, 0.3) clipped to ±0.3. The gripper returns to 0 at the end. ~140–600 steps. wz command sign is opposite to the yaw rate (as in place_expert).
    - **Backtrack.** The last K measured arm+gripper positions replayed in reverse as targets, recorded base commands reversed with flipped sign, then DP reset (seed of the next attempt). K candidates from calibration: median steps from first closure to the failure moment m = 51 → {25, 51, 102}.
    - **Select.** Gripper–object distance from the policy's own object-relative input (C2 noise included) minus the FK EE position, and object bearing; backtrack iff distance ≤ r_thr and |bearing| ≤ 0.5.
    - **Phase 0 S2 nominal on 6.0.1 with sim.reset: 39%; recoverable ratio 40/61 = 65.6%** (standing 38, holding 2, toppled 21; grasp_fail 24 = 8 standing / 16 toppled; lift_drop 37 = 30 standing / 2 holding / 5 toppled).
23. **User feedback 2026-12-11 17:00 (applied; reasoning checked against the data):**
    - **Calibration target revised (deviation from paper §8 L262, recorded here).** "20–40 pt below nominal" assumed S2 ≈ 64%. With C0 = 42% it would mean 2–22% success. New rule: for each of C1–C3 take the strongest queued variant with success ≥ 20%. Keep the condition only if that success is < 35% (otherwise drop it from Exp1 main and report "robust to this perturbation"). Calibration stops after the variants already queued (C1c, C2b, C3b, C3c), because N=50 CIs are ±13 pt. Strength is still chosen on success only (§8 L263).
    - **First-failure split** (`thesis/scripts/analyze_first_failure.py`; calibration pair N=50, RESULTS.md §3):
      - All 29 no-detection failures end toppled, but at the first failure decision only 16 were toppled; 13 were standing and the policy knocked them over later (median 129 steps after).
      - Recoverable at the first failure = 13/29 = 44.8%. Upper bound = 34/50 = 68%. GT restart rescued 5/13.
      - The feedback's own figures (12/29 recoverable, 66% bound) were approximations. The measured ones are above.
    - **Pairing check:** 50/50 pairs bitwise identical up to the first failure decision, except float32 rounding in the logged contact-force magnitude (≤ 3.5e-7 relative, no effect on any state or decision). All 20 no-decision episodes have identical results.
    - **Camera check before image collection (done ~17:00): rendering works (no driver change needed), but it found a capture bug, now fixed.**
      - The rgb annotators lag the scene by two renders (`thesis/scripts/cam_latency_diag.py`, 3 trials: renders 1–2 return the old frame, render 3 is mixed, current from render 4). With the old 2 renders per capture every image showed the state of the previous capture. E.g. a held, lifted bottle came out as empty jaws plus a bottle lying far away; Jd and J3 images of the same step differed.
      - Fix: `capture()` renders 6 times. Event saves reuse the capture the judge made at the same step, so the VLM arm saves exactly what the VLM saw.
      - Re-check on the same 8 seeds: held → bottle between the jaws (wrist); dropped-standing → upright bottle in front of the base camera; toppled → lying bottle. Pairing with the camera-less arm still 8/8 bitwise.
      - Images captured before this fix (smoke / camdiag / pipeline-test sets, incl. the 2B/8B pipeline answers) are invalid. No queued image job had run yet.
    - **Phase 4 (VLM) progress:**
      - Closed-loop VLM arm smoke-tested: `rec_runner --judge vlm|fusion` starts `local_vlm_server.py` itself (`--vlm_autostart`, dies with the runner) and stops it at the end.
      - Prompt versions are self-contained: text plus optional `keys.json` naming the cameras per question.
      - First check on 37 calibration images (8B, bf16):
        - v1 (both images, generic) gave false "DROPPED" on held bottles.
        - Wrist-only prompts answered UNKNOWN on every empty-gripper image (plain grey floor).
        - v5 (wrist only, binary HELD/DROPPED for J1/Jd; base only for J3/J4) gave Jd 10/10, J1 2/2, J3 5/6 (1 unknown).
      - Prompt selection will be done on the dev images (`e3dev_s2_gt`, `e3dev_s4`) and frozen before any test image is judged.
    - **Queue order (paper §5 priorities):**
      - Calibration → dev S2 images → exec / backtrack-K calibration → dev S4 images → Exp1 C0 arms → Exp1 C1–C3 arms → Exp2a (P2, also the Exp3 S4 test images, P1) → Exp1b C0, C1 (P2) → closed-loop VLM / Fusion (Exp1 C0, C2) → Exp2b (P3) → Exp1b C2/C3.
      - If time runs short, drop in this order: P4 → P3 → Exp1b extra conditions.

24. **User feedback 2026-12-11 17:30 (second round; all items checked against code/data, RESULTS.md §0–§4):**
    - **Simulator version.** The feedback's prose said "run the paper experiments on 5.0" but its instructions said "unify on 6.0.1". Followed 6.0.1: 5.0 can't render on this driver and the VLM judge needs images (decision 14).
      - Every thesis result is 6.0.1 (each log loads PhysX 110.1.13). 5.0 appears only in labelled context rows (R0-ref, R4, R5, stack-A, training-code check), each with a 6.0.1 counterpart. Nothing to re-run.
      - RESULTS §0 records "training 5.0 / evaluation 6.0.1" with the held ≥ 15 evidence (63% vs 66%; Exp1 runner 64%).
    - **sim.reset vs physics values:** 0 of 2709 values change (`thesis/scripts/simreset_props_diag.py`). Training's tuned `dynamics_json` is not used by any eval code. The measured arm limits equal the baked ones. The 13-point no-reset/reset gap is not a reverted parameter.
    - **Recovery mechanics.** No teleporting (only episode start and the Exp2 hand-off set state directly); all recovery steps are in the budget.
      - The restart base controllers used the GT object/cup pose. They now drive from the policy's own observation (S2 obs [21:24] incl. C2 noise/occlusion; S4 obs [21:24]).
      - Not arrived within 600 steps → `recovery_timeout` (failure).
      - C0 smoke test: same end pose as before (100005: dist 0.983, e_yaw −0.004, 141 steps).
      - Calibration re-run `e1cal_c0_gt2` (N=50): 23/50 = 46% vs old 52%, paired p = 0.375. Restart commands are identical to ≤ 5e-4, so the gap is chaotic re-roll after the recovery, not the controller (RESULTS §0).
    - **Crash handling:** `run_queue.sh` now has a per-job stall watchdog (30 min) and up to 3 retries (resume per seed). The queue was switched to it at a job boundary 17:46 (old loop stopped by PID, running job left to finish).
    - **Not-rescued 8 (C0 GT):** 5 retries used up with the bottle still standing (lift_drop again, limit 1), 2 knocked over by the policy during the retry, 1 toppled during the recovery motion.
    - **held ≥ 15** is now logged per episode (`max_good_run`, `hold15`) and reported by `analyze_rec.py` for every arm (from traces for older runs). Primary metric stays held ≥ 200. C0 no-detection: 64%.
    - **C3 = C3b** (delay 3, arm noise 0.02: 28%; C3c 14% too strong). Exp1 main C3 arms queued after C2.
    - **VLM prompt selection on the dev set (`e3dev_s2_gt`, 100 dev episodes; 8B bf16, greedy). Balanced accuracy:**

      | prompt | J1 (n=51) | Jd (n=154) | J3 (n=85) |
      |---|---|---|---|
      | v1 generic, both images | 0.61 | 0.31 | 0.83 |
      | v5 wrist-only binary J1/Jd, base-only J3 | 0.97 | 0.95 | 0.80 |
      | **v7** = v5 J1/Jd + v1 J3 | **0.97** | **0.95** | **0.83** |
      | v8 J3 with shape description | | | 0.83 |

      - **v7 frozen for J1/Jd/J3** (carried into v12, below).
      - J3 errors are mostly toppled bottles hidden behind the low arm in the base view (6 → unknown, 6 → standing); a prompt can't fix occlusion, so iteration stopped to avoid overfitting dev. These errors cost steps, not success (a toppled bottle can't succeed). The success-relevant standing recall is 0.955 (1 error: a tilted bottle, upright 0.81).
      - **J4 on the S4 dev set (`e3dev_s4`, 60 episodes; J4 image at the detection arms' J4 point: 35 placed / 5 not placed). Balanced accuracy:** v7 (base view) 0.46 (the placed bottle is hidden behind the lowered arm); v9 (wrist + base) / v10 / v11 (wrist, "was it placed?") 0.50, all "placed" (in failures the raised wrist camera sees a plain wall, read as a close-up bottle); **v12** (wrist, neutral visual question "is a round white cap visible right above the fingers?") **0.93** (placed 30/35, not placed 5/5).
      - **Frozen prompt = v12** (J1/Jd/J3 files and camera keys byte-identical to v7, so dev S2 numbers carry over; J3 on S4 drops 12/12). Queue VLM/Fusion lines point to v12. Only 5 dev negatives, so J4's dev estimate is rough.
      - S4 dev success 34/60 = 56.7% [44, 68] (no rounding) vs 23/30 = 76.7% on calibration seeds (runner.py). Check `s4cal_q01` (new runner + rounding, same 30 seeds): 20/30 = 66.7%; per seed 15 both, 8 old only, 5 new only, McNemar p = 0.58.
        - Hand-off S2 attempt counts differ in 10/30 seeds: runner.py builds the seeded initial pose in float32 tensors, rec_s4_runner in float64 then casts. That's a last-digit difference, and S2 amplifies it chaotically. Not a bug; both sample the same distribution, and all Exp2 arms use rec_s4_runner. RESULTS §4.
      - Closed-loop arms queued: e1_c0_vlm/fusion after the Exp1 C1–C3 arms; e1_c2_vlm/fusion after Exp1b. **Fusion margin = 0.03** (`thesis/scripts/fit_fusion_margin.py`, calibration runs e1cal_c0_gt/gt2/exec, 671 unique Jd checks). Paper §7.5 says only "Exec when confident, VLM when ambiguous". Operational rule: a |block − jd_block| band goes to the VLM if Exec's error rate there exceeds the VLM's dev Jd error (0.052). Result: 11% of Jd checks go to the VLM, and all 13 Exec errors fall inside the margin.
      - Exec arm J3 = "unknown" by design (L102); 19/50 `toppled_during_recovery` in `e1cal_c0_exec` were already toppled at the decision (Exec can't see object state). Analyses split them by the GT state at the decision.
    - **Exp1b parameters (RESULTS §2):** K = 25 (backtrack success 29 / 27 / 28 of 60 for K = 25 / 51 / 102). Select r_thr = 0.0416 m (composite 24/50 vs restart 23/50; one discordant seed, so weakly determined). The 8 Exp1b arms (C0, C1 × backtrack/select × GT/exec) are queued after `e2a_s4`; the restart and no-detection arms are shared with Exp1.
    - **Closed-loop smoke test with the frozen prompt v12 + Fusion margin 0.03** (calibration seeds 100005, 100011; outputs deleted): VLM server autostart 9–12 s; both arms end as the GT arm (toppled at 621; success at 824/825). Fusion sent 1 of 20 Jd checks to the VLM on 100011. VLM latency 0.23–0.32 s (first call 0.9 s).
      - The VLM arm alarmed at Jd t=237, 10 steps before the GT drop criterion (out of the gripper ≥ 5 steps) at 247, while the bottle was slipping. Primary definition unchanged (GT at the decision step = false alarm). Analysis adds a secondary count: "early detection" = an alarm followed by a GT drop within 20 steps.
    - **Fusion margin re-examined after Exp3 on C0 test images, kept at 0.03.** On the image set Fusion's Jd (0.925) is below Exec's (0.989), because every real drop (block ≈ 0, 0.0093 from the threshold) falls inside the margin and goes to the VLM (drop recall 0.91).
      - The image set holds only 2 of the arm's 12 Exec false alarms (images are saved at first checks, GT drops and decisions). Those false alarms sit in the same band as the drops, and they are what Fusion is meant to fix (calibration band error: Exec 12.8% vs VLM ≈ 6%).
      - The rule was fixed before any test data and still gives a defensible answer for that band, so it is not changed after seeing test results. RESULTS §6 reports the caveat; the closed-loop arm decides.
    - **CPU: switched to `performance` by the user on 2026-12-12 ~13:40 (EPP performance; results unaffected, the simulator is deterministic). Before:** power profile `balanced`, governor `powersave` (amd-pstate default); cores average 4.86 GHz under load vs 5.88 GHz max. Switching to `powerprofilesctl set performance` is the user's call.

25. **S4 runner was not reproducible run to run; fixed by rounding the contact force in the S4 obs (2026-12-11 20:20).**
    - Found while re-running `e3dev_s4`: the same seeds ended differently in every run.
      - Seed 200001 ended at step 1427 / 1443 / 1458 / 1448 / 1467 in five runs.
      - Seed 200000 succeeded in 1 of 5 runs (timeout in the other 4).
    - Cause: the S4 obs (`skill3_bc_obs.py`, protected) carries the raw contact-force magnitude at index 24.
      - The GPU contact-force sum differs in the last float32 digit between processes (≤ 4e-6 N; S2 shows the same, decision 23).
      - S4 policy input therefore differs at step 0, the gripper differs by 1e-6 at step 2, and the run diverges chaotically.
      - S2 is unaffected (its obs has no force magnitude; bitwise pairing 50/50).
      - Rendering is not the cause (with and without cameras both diverge).
    - Fix, runner only: `--cf_quant 0.1` rounds obs [24] to a 0.1 N grid (0.5% of the ~20 N grasp force) before the S4 policy.
      - Two runs (each sharing the GPU with other jobs) were bitwise identical in every physical column over 6000 + 1465 steps, while raw cf still differed by ≤ 3.8e-6 N.
      - A run-to-run difference can still survive only where a value sits on a rounding boundary (expected ≈ 4e-5 per held step).
      - This is fixed quantization for reproducibility, not noise or augmentation (BC rule), and no protected file changes.
    - Applied to all Exp2 arms (e2a_s4, e2b_s4_gt, e2b_s4_exec), so Exp2b vs Exp2a stays paired up to the first decision. Without it, a "broken by a false alarm" episode couldn't be told apart from chaos.
    - Check queued: `s4cal_q01` (new runner + rounding, the 30 calibration seeds of `s4eval_bcv4` = 23/30).
    - Earlier single-run S4 evals (`s4eval_*`, runner.py) carry this run-to-run noise. Their large differences (BC v4 23/30 vs deployed 1/30) stand.
    - `e3dev_s4` (dev images only) runs without rounding; it only needs representative states.
    - Also in `e3dev_s4`: the no-detection arm now saves a J4 image where the detection arms judge J4 (gripper open, no contact for 20 steps after phase B). Before, J4 images existed only for failures (end-of-episode, now `J4end`). The first try was stopped at episode 5 and its outputs deleted; the queue re-ran it from the start.
      - Note: Kit ignores SIGTERM (the process hung); SIGKILL to the group was needed, as in the queue watchdog.

26. **User feedback 2026-12-12 midday (checked against code/data; RESULTS §0, §5):**
   - C1 = C1c confirmed (identical arguments, same generator; measured start poses KS p = 0.44 / 0.70 calibration vs test). The current-code rerun of the 50 calibration seeds reproduces 12/50 with 50/50 traces bitwise equal, so 24% vs 43% is the seed draw (Fisher p = 0.015). Main C1 and Exp1b kept.
   - Rescued/broken per condition × arm, with broken episodes classified from the no-detection traces: 82–90% of GT-broken = policy re-opened and re-grasped by itself after the decision (`analyze_broken.py`). Steps reported split by outcome ("time to notice a failure"; successes slightly slower).
   - Grace-period arm (wait T, then restart): offline estimate from the no-detection logs gives at most +1.0 pp (T ≤ 125), worse for longer T; below the +3 pp bar, so not run (`grace_offline.py`).
   - Experiment-code hash per run (`code_hash.py`): all Exp1 runs share one code hash (`859a49e051` after adding j1_trigger.json to the hashed files; `dda2a9e489` without it).
   - **Reporting error found by the user:** the 12:29 status gave C3 GT as "33.0%, rescued 27 / broken 6". Those came from the 11:51 analysis output, when C3 GT had 166 of 200 episodes done (66 successes). Final: C3 GT 86/200 = 43.0%, rescued 30 / broken 6. Pairing re-checked for all 8 pairs (same seed sets, no duplicates, arm − none = rescued − broken). Fix: every table / figure / analysis script now leaves out arms with fewer rows than their config's N.
   - Thesis writing: the department template (HWP, length, table-of-contents rules) and the 작성계획서 that paper.md refers to are not on this machine or in Notion (searched 12/12). **Needed from the user** before drafting in the official format.

27. **User feedback 2026-12-12 afternoon (plan v2 = `~/Downloads/졸업논문_초안_계획.md`, overwritten as v2).** "No retraining / no extra data" holds only for the S2 experiments; S3/S4 retraining (decisions 16–21) is reported as the plan's "correction/retraining" (ch.4 §5). Data: S4 BC v4 60 demos / 78,832 samples; carry BC v2 26 demos / 46,800 samples. Carry on all 40 seeds: 20/40 → 34/40, p = 0.0005 (the 38-seed numbers in decision 21 were partial). Measured carry motion (`carry_speed_compare.md`): retrained turns 0.40 vs 0.74 rad/s, translates 0.264 vs 0.230 m/s; 15 of the old policy's 20 drops were in translation segments. S4 performance is reported from Exp2a only; 76.7% goes to appendix C row 17. Tilt experiment queued after Exp1b (`e2t_s4_tilt`): S2 under C3 (new default-off flags `--s2_delay 3 --s2_arm_noise 0.02` in `rec_s4_runner`, added before any Exp2 test run; default run reproduces `s4cal_q01` seed 100000, physical columns bitwise), S4 under C0, seeds from `select_tilt_seeds.py` (C3 end-of-hold < 0.8: 29 available, ≥ 0.9: 47; 76 seeds). Expected queue end ≈ 12/13 midday.

28. **GPU contention corrupted one episode (12/12 13:19, found 13:48).** My `rec_s4_runner` default-check runs (13:15–13:25) shared the 24 GB GPU with the queue's `e1_c0_vlm` arm and the VLM server; PhysX GPU kernels failed to launch in `e1_c0_vlm` from 13:19:20 to 13:20:16 (8006 errors). Affected: only seed 300033 (ep 34, `recovery_timeout` t = 2001; its trace differs from the no-detection arm from step 0). Every other `e1_c0_vlm` episode matches the no-detection trace bit for bit up to the first decision (120/120 at the check), C3 Exec 200/200 (it ran during my figure renders), and no other experiment log has these errors. Fix: seed 300033 re-run alone in the queue right after the arm (`e1_c0_vlm_s300033`, same command), then `thesis/scripts/merge_rerun.py` replaces the row/trace/images (old row kept in `e1_c0_vlm.replaced.jsonl`). A later S4 figure render (13:40) also failed on GPU memory and was stopped; it did not touch the queue arm. **Rule from now on: no GPU job of mine runs while the queue runs an Isaac arm; renders go into the queue.**
29. **Exp2b S4 limits = 2 x the S4 training demos (user correction 12/12 21:40, then the merged feedback 12/12 ~22:30; replaces the 21:30 note that kept Js at 600).** The user's eval rule (limits = 2 x the training data's mean length) had not been applied to S4: Js used paper.md's 600 (2 x v25's internal fallback 300) and the S4 attempt limit was 2000 (= training). From the 60 BC v4 demos only (`thesis/scripts/s4_demo_phase_stats.py` → `thesis/results/s4_demo_phase_stats.json`), with phases split by the **runtime latches** (A = obs col 35 = obs_a; B ends at obs col 52 = place latch = obs_c; C ends at the obs_d rule recomputed from the obs; note obs cols 53/54 are per-step geometric flags, not latches — a first attempt that used them gave B 720 / C 340 and was discarded): length mean 1314 → **S4 attempt limit 2630**; phase means A 254 / B 443 / C 573 / D 44 (demos end ~40 steps after rest) → **Js per phase 510 / 890 / 1150 / 90**. Policy check: `e2a_s4` successes spend median 440 steps in B and 558 in C, matching the demos. New default-off flags in `rec_s4_runner`: `--t_stall_phase`, `--s4_resip` (deployed baseline); defaults = the Exp2a code path. Code for Exp2b: commit `c51f4fa`, code hash `fd70005a9c` (also includes the limit-after-release rule below). Offline on `e2a_s4`: 600 fires in 15 later successes / 24 stalled timeouts / 2 drops; new in 4 / 24 / 2. Exp2a is not re-run (judge none: one attempt for the whole 6000 budget; successes by 2000/3000/6000 = 110/112/113). Exec J4 = "unknown" never triggers recovery (`rec_s4_runner.py:775`, `:779-780`); but an attempt that reaches the limit after release, not held, goes `limit_free` → J3 → re-grasp (`:799`); in `e2a_s4` one success (300068, released at 2630, rest 2716) would take that path. **User decisions (12/12 ~23:00, recommended options):** (1) after release (release latch set, J4 not "not_placed") the attempt limit no longer re-grasps; the attempt runs on to the budget (appendix C row 19); (2) S2 attempt limit 1400 kept (demo-mean rule would give 3500, but the limit cut 1 of 83 C0 successes and 1 of 95 J1 decisions; appendix C row 20). Queue (user order): Exp1b → pairing-check runs (`e2bchk_gt/exec`, 8 seeds) → deployed S4 baseline `e2a_base_s4` (55D BC epoch500 + ResiP v25, test 300000–300049, cf_quant 0.1, budget 6000) → `e2t_s4_tilt` (exploratory: 29 tilted seeds) → C2 VLM/Fusion → Exp2b (GT first).

## Progress (2026-12-10)
- 2026-12-13 18:40: **all queued runs done** (queue empty 18:21, 0 GPU errors, no failed jobs). Exp2b GT 64.5% / Exec 63.0% vs none 56.5% (p 1.5e-4 / 9.8e-4; Exec vs GT 0/3: 2 misplacements need J4, 1 Jd false alarm). C2 VLM 29.0 / Fusion 29.5 (= GT 29.5; Fusion 2.7 VLM calls/ep). Deployed S4 baseline 5/50 vs BC v4 28/50 (p 1.6e-6). Tilt (exploratory): 4/76 after a C3 S2 hand-off, no tilt gradient. Exp1b: restart best in all four cells. All pairing checks passed. Tables 4-2, 6-7; RESULTS, NOTES, appendix A/C/D updated. Next: results freeze (12/15), body draft.
- 2026-12-13 19:30: all chapter drafts (ch0 abstracts, ch1-ch7) in thesis/draft; Word build thesis/scripts/md_to_docx.py -> thesis/word (55 pages with references).
- 2026-12-12 16:50: C0 VLM / Fusion done (both 45.0%, vs none p = 0.28 / 0.26, no judge differs from another in C0; Fusion uses 82% fewer VLM calls). Seed 300033 clean rerun merged (decision 28). Real judge false alarms cost less than NoisyGT's random ones (RESULTS §5). Figs 2-1, 2-2, 4-3, 5-1 made. Exp2a running (49/200 at 16:35, ~1.6 min/episode → ends ~20:30); then fig 4-4 render, Exp1b C0/C1 (8 arms, ~7 h), e2t tilt (~2 h), C2 VLM/Fusion (~2 h), Exp2b gt/exec (~11 h) → queue ends ~12/13 18:00.
- 2026-12-12 13:10: Exp1 C0–C3 none/GT/Exec complete (test N=200 each); C3 in RESULTS §5, appendix A–D written, figs 4-1/6-4/6-5 made. Strict-success sensitivity: C3 Exec not significant under "upright most of hold ≥ 0.7" (p = 0.093). Queue: e1_c0_vlm (running) → e1_c0_fusion → e2a_s4 → Exp1b C0/C1 (8 arms) → e1_c2_vlm/fusion → e2b_s4 gt/exec.
- `CURRENT_STATE.md` and `paper.md` v3 committed and pushed to `stage1_server` (9879767); branch `thesis/failure-recovery` created.
- R0-ref running: unmodified `eval_s3`, 100 envs / 100 episodes, `resip_final`. Log `thesis/logs/r0ref_run1_20261210_220227.log`, results `thesis/results/r0ref_run1_20261210_220227.jsonl`. The first attempt crashed on the prim path (decision 1).
- `thesis/src/per_env_dp.py` + `thesis/scripts/test_per_env_dp.py` done: test ALL PASS on S2 30D / S4 55D (equivalent to the original agent; independent of batch composition; per-env reset; inactive envs don't advance). TF32 is off (strict_fp32) so results don't depend on batch composition; R0-ref (eval_s3) runs with TF32 on, so expect ~1e-4 action-level differences.
- Seeded runner `thesis/src/runner.py` (s2only/s2s4 × rounds/async) and `seeds.py` / `summarize.py` done. Same seeds give identical results (`r4_g030_d1` vs `r4b_g030_d1`: 100/100 identical status and steps).
- Throughput (RTX 3090, 100 envs, S2 only): about 25–31 steps/s = 2.5–3.1k env-steps/s. 100 S2 episodes take about 30 s.

## Stack A/B (2026-12-10 23:56 – 12-11 00:30, done → 6.0.1)
- Background: on 5.0 + driver 595 no rendering is possible at all, and VLM judge camera images + GUI checks are required → must pick either driver downgrade or Isaac Sim 6.0.1 (`~/.local/share/isaac-render-repair`: pip isaacsim 6.0.1 venv, py3.12, PhysX 110.1.13, torch 2.11, numpy 2.3, diffusers 0.39; Isaac Lab = 2.2.0 source + import-path shims in 14 files). The user confirmed the GUI works on 6.0.1.
- Measurement: S2 alone, env=1, limits x2, calibration seeds 100000–100099, grip 0.30, delay 1, same robot USD (`~/lekiwi/lekiwi_robot.usd`). A = 5.0 headless (`s2_e1_g030_d1_x2`), B = 6.0.1 (`s2_e1_g030_d1_x2_i601`, `thesis/scripts/run_isaac601.sh`). Run sequentially (`thesis/scripts/run_stack_ab.sh`).
- Decision rule: if B ≈ A or better → switch all thesis experiments to 6.0.1; if B is clearly worse → recommend driver downgrade.
- **B (6.0.1, env=1, x2) result: S2 52/100 = 52% [42.3, 61.5]** (success 52, topple 44, nolift 4).
  - Paired with A: discordant 25 (6.0.1 only) vs 17 (5.0 only), McNemar p=0.28, so no significant difference. Only 27 seeds succeed on both stacks: individual trajectories diverge a lot because of the physics version.
  - Funnel: hold ≥15/50/200 = 66/60/52 (A: 63/55/44). Topples before grasp 20 (A: 22). One success after 900 steps (t=1597).
  - **Repeatability:** a re-run of 10 seeds matches the A/B record on all 5 fields, 10/10. 6.0.1 is also deterministic, so a paired design (same seed, identical up to the intervention) is possible.
- **Decision 14 (2026-12-11): switch all thesis experiments to Isaac Sim 6.0.1** (pre-registered rule: B ≈ A or better).
  - Reasons: rendering works (needed for the VLM judge and GUI checks); S2 is not significantly different from 5.0 (point estimate +8%p); it is deterministic; no sudo or driver change.
  - Cost: PhysX differs from training (107.3→110.1), so absolute numbers are not directly comparable with the 5.0 / server figures. All comparisons inside the thesis use the same stack, so internal validity holds. State this in the paper's limitations.
  - **Phase 0 S2 criterion (≥50%): 52%, met** at the point estimate (95% CI lower bound 42%, so marginal).
- **A (5.0, env=1, x2) result: S2 44/100 = 44% [34.7, 53.8]** (success 44, topple 55, nolift 1).
  - Same seeds at 100 env (R4 g030 d1): 17%. Discordant pairs 33 (env1 only) vs 6 (100env only), exact McNemar p=1.4e-5. **The env-count effect is statistically confirmed.**
  - All successes happened within 900 steps (max 891, median 410), so the 2x limit did not contribute.
  - Funnel, env1 vs 100env: hold-run ≥15 63% vs 33%; ≥50 55% vs 22%; ≥200 44% vs 17%. Topples: 22 of 55 happen before any grasp.
  - The training SR definition (held ≥15) at env1 is ≈ 63–66%, which matches the ckpt name "64%". So the 64% is probably a held≥15 measurement with few envs (inference).
- (prelim, 8 eps) **env count effect:** same 8 seeds, 100 env 3/8 vs env=1 6/8 (all 6 env=1 successes are within 900 steps, so not a limit effect). Matches the user's observation → the earlier 100-env numbers (17% etc.) likely understate.

## Phase 0 results (2026-12-10)
| run | condition | result (Wilson 95%) |
|---|---|---|
| R0-ref | unmodified eval_s3, resip_final, 100 ep | place_rest **0/100 [0, 3.7]**; placed_ok 3/100; drop 78 (57 of them in Phase A within 11 steps of hand-off), timeout 19; mean attempts 7.7 |
| R4 g0.30 d1 (nominal) | S2 alone, held-200 | **17% [10.9, 25.5]** (topple 81, nolift 2) |
| R4 g0.30 d0 | | 14% [8.5, 22.1] |
| R4 g0.25 d1 | | 16% [10.1, 24.4] |
| R4 g0.25 d0 | | 19% [12.5, 27.8] |

- Gripper scale and delay make no difference to S2 (14–19%, CIs overlap).
- S2 funnel (R4 nominal): any good_hold 42% → consecutive hold ≥15 steps 33% → ≥50 steps 22% → ≥200 steps 17%. Most failures are topples (median step ~240); 57 of 81 topples happened before any grasp (the bottle tips over on approach).
- R0-ref trace: of 92 lifted attempts, 37 already had objZ < 0.04 (dropped) before S4 started → `eval_s3`'s round-synchronous wait (S2 policy keeps running until step 800) is the main source of drops at S4 entry.
- The training-reported "64%" = deterministic EVAL with 512 envs, a single 700-step attempt each (topple doesn't terminate; S2 env sets grasp_success_height=1.0), counting envs that held for 15 consecutive steps (held = verified grasp & dual contact & ee<0.10 & objZ>0.05). Max over EVAL iterations. Our comparable number (≥15-step hold, single attempt) = 33%.
- **Training-code check:** ran unmodified `train_resip.py` locally (resume resip64% actor, 512 envs, 700 steps, first iteration = deterministic EVAL; log `thesis/logs/trainres_evalcheck_20261210_231344.log`) → **SR=31.84%** (G=188, n15+=163). Matches our runner's comparable number (33%) → the runner reproduces the training code, and this checkpoint scores ~32% locally on training's own metric. No log survives showing how "64%" was measured (repo, backup and memory searched). The only server-measured value in this lineage is v6.4b best SR=28.91% (consistent with ~32% here). → "64%" is probably not the deterministic EVAL SR (ckpt iter=100 isn't an EVAL iteration either).

## Environment check (2026-12-10, at the user's request)
- Only Isaac env = `env_isaaclab` (`~/IsaacLab/.conda_env` agrees). pip freeze matches `export/env_isaaclab.lock.txt` (2026-06-18) exactly (380 packages, 0 differences).
- Runtime (measured in a headless app): binary Isaac Sim `~/isaacsim` 5.0.0, Kit 107.3.1, omni.physx 107.3.18, torch 2.7.0+cu128, numpy 1.26.0, scipy 1.15.3, warp 1.7.1, Isaac Lab 0.44.9 (2.2.0). Matches the server lock (`secondserver/env_rl_train.lock.txt`: isaacsim 5.0.0.0, torch 2.7.0+cu128, numpy 1.26.0, scipy 1.15.3).
- Traces of other work: 3/9 numpy 2.4.3 / h5py installed into `~/isaacsim/kit/python` (filtered out of PYTHONPATH by `setup_conda_env.sh` → runtime numpy is 1.26.0, no conflict); IsaacLab `apps/*.kit` registry 106→107; ROS humble (py3.10) paths in sys.path (nothing core imported from them). Since 2026-06-18, Isaac Sim, the IsaacLab source and the robot/object assets are all unchanged.
- Robot USD: the training contact path is `/Robot/LeKiwi/...` (ckpt args, Feb local teleop, every code default). The current `~/lekiwi/lekiwi_robot.usd` has defaultPrim LeKiwi, so the hierarchy differs (`~/Downloads/lekiwi_robot.usd` has been lost). `~/Downloads/lekiwi2.usd` has `/World/LeKiwi` but no defaultPrim → Isaac Lab spawn fails (run `r4usd_dl2` crashed). Composed physics of the two files: identical apart from 3 items (wrist-roll axis token blank vs X, 1–3 mm in localPos1 of axle_0/1).
- Object USD: local `model_clean.usd` = 32 convex colliders + GraspFrictionMaterial (1.5/1.0). `model_clean_server_307.usd` has no colliders at all (run `r4obj307`: the bottle falls through the floor at objZ −1.46) → can't be the training file.
- Conclusion: there's no evidence of a version conflict or a missing dedicated env.

## Known differences (training vs eval)
- action delay: train 1 / eval_s3 0
- S2 grip: 0.30 / 0.25
- phase D grip: milestone-based / 0.30
- S4 limit: 2000 / 3000
- cup mass: 50 / 0.54
- hand-off: immediate / round end
