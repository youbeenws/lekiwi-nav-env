# thesis STATUS

## Decisions needed from the user
- None yet.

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

## Progress (2026-12-10)
- `CURRENT_STATE.md` and `paper.md` v3 committed and pushed to `stage1_server` (9879767); branch `thesis/failure-recovery` created.
- R0-ref running: unmodified `eval_s3`, 100 envs / 100 episodes, `resip_final`. Log `thesis/logs/r0ref_run1_20261210_220227.log`, results `thesis/results/r0ref_run1_20261210_220227.jsonl`. The first attempt crashed on the prim path (decision 1).
- `thesis/src/per_env_dp.py` + `thesis/scripts/test_per_env_dp.py` done: test ALL PASS on S2 30D / S4 55D (equivalent to the original agent; independent of batch composition; per-env reset; inactive envs don't advance). TF32 is off (strict_fp32) so results don't depend on batch composition; R0-ref (eval_s3) runs with TF32 on, so expect ~1e-4 action-level differences.
- Not started: seeded runner (`thesis/src/runner.py`, rounds/async modes), R0/R1/R2/R4/R5, throughput measurement.

## Known differences (training vs eval)
- action delay: train 1 / eval_s3 0
- S2 grip: 0.30 / 0.25
- phase D grip: milestone-based / 0.30
- S4 limit: 2000 / 3000
- cup mass: 50 / 0.54
- hand-off: immediate / round end
