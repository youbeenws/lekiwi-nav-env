"""Exp 2a (paper §5): S4 judgments without recovery, evaluated offline on runner.py s2s4 traces or on
rec_s4_runner traces (judge none; format detected from the trace columns).

Usage: python thesis/scripts/judge_s4_offline.py <run_name> [--exec_thr thesis/configs/exec_thr.json] [--json out.json]

Per S4 episode (the lifted hand-off attempt), from the per-step trace:
  phase index  A (s4_obs_a) -> B -> C (s4_obs_c, lowered-complete latch) -> D (s4_obs_d, retract latch)
  held (GT)    contact > 0.55 and gripper < 0.65 (eval_s3 holding without the height term; near the floor a held
               bottle is legitimately below 5 cm)
  Js  (stall)  checked every 10 steps: the phase index has not changed for T_stall steps (per phase; default 2 x the
               training demos' mean phase duration, thesis/results/s4_demo_phase_stats.json; --t_stall 600 = paper.md) and the object is
               still held. GT uses GT held; ExecFeedback uses the gripper-block signal (block > jd_block) instead.
  Jd  (drop)   every 10 steps before the release phase (C): "out of the gripper now?" GT = held off >= 5 steps.
               ExecFeedback: block < jd_block (same physical gripper as S2; thresholds from S2 calibration).
  J4  (result) at the S4 end: GT = eval_s3 placement (place / place_open / place_rest, object upright at the end);
               ExecFeedback -> unknown (paper §7.3). Recorded so that VLM images can be taken at the same points.
Also: S4 success at 2000 / 3000 / 6000 steps (place_rest step within the limit), the §6 failure type with the object
state at the failure moment and the recoverable ratio, and per-judge confusion / balanced accuracy for Js and Jd.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T_PH = [600] * 4   # set in main()
EVERY = 10
UP_THR = 0.7


def roll_mean(x, w=5):
    c = np.cumsum(np.r_[0.0, x])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (100 * (c - h), 100 * (c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--exec_thr", default=os.path.join(REPO, "thesis", "configs", "exec_thr.json"))
    ap.add_argument("--json", default="")
    ap.add_argument("--t_stall", default="", help="'A,B,C,D' or one value; default: s4_demo_phase_stats.json exp2b")
    a = ap.parse_args()
    thr = json.load(open(a.exec_thr))
    global T_PH
    if a.t_stall:
        v = [int(x) for x in a.t_stall.split(",")]
        T_PH = v * 4 if len(v) == 1 else v
    else:
        T_PH = json.load(open(os.path.join(REPO, "thesis", "results", "s4_demo_phase_stats.json")))["exp2b"]["t_stall_phase"]
    print(f"[2a] Js T_stall per phase A,B,C,D = {T_PH}")
    recs = {r["seed"]: r for r in map(json.loads, open(os.path.join(REPO, "thesis", "results", f"{a.run}.jsonl")))}
    conf = {"Js": {"gt": collections.Counter(), "exec": collections.Counter()},
            "Jd": {"exec": collections.Counter()}}
    lat = collections.defaultdict(list)
    eps = []
    for f in sorted(glob.glob(os.path.join(REPO, "thesis", "data", "traces", a.run, "*.npz"))):
        seed = int(os.path.basename(f)[:-4])
        r = recs.get(seed)
        if r is None or r.get("status") == "s2_exhausted":
            continue
        z = np.load(f)
        d, c = z["data"], [str(x) for x in z["cols"]]
        if "s4_obs_a" in c:      # runner.py s2s4 trace: keep the S4 rows
            d = d[d[:, c.index("phase")] == 3]
            na, nc, nd = "s4_obs_a", "s4_obs_c", "s4_obs_d"
        else:                    # rec_s4_runner trace, judge none: every row is S4 (t = 0 at the hand-off)
            na, nc, nd = "obs_a", "obs_c", "obs_d"
        if len(d) == 0:
            continue
        g = lambda n: d[:, c.index(n)]  # noqa: E731
        pa, pc, pd = g(na) > 0.5, g(nc) > 0.5, g(nd) > 0.5
        ph = np.where(pd, 3, np.where(pc, 2, np.where(pa, 0, 1)))
        held = (g("cf") > 0.55) & (g("grip") < 0.65)
        blk = roll_mean(g("grip") - g("grip_tgt"))
        up, oz = g("upright"), g("objz")
        T = len(d)
        last_change, off = 0, 0
        gt_js_t, ex_js_t, gt_jd_t, ex_jd_t = -1, -1, -1, -1
        for t in range(T):
            if t > 0 and ph[t] != ph[t - 1]:
                last_change = t
            off = 0 if held[t] else off + 1
            if t % EVERY:
                continue
            stuck = (t - last_change) >= T_PH[ph[t]]
            gt_js = stuck and held[t]
            ex_js = stuck and blk[t] > thr["jd_block"]
            conf["Js"]["exec"][(gt_js, ex_js)] += 1
            if gt_js and gt_js_t < 0:
                gt_js_t = t
            if ex_js and ex_js_t < 0:
                ex_js_t = t
            if ph[t] < 2 and t > 10:
                gt_d = off >= 5
                ex_d = blk[t] < thr["jd_block"]
                conf["Jd"]["exec"][(gt_d, ex_d)] += 1
                if gt_d and gt_jd_t < 0:
                    gt_jd_t = t
                if ex_d and ex_jd_t < 0:
                    ex_jd_t = t
        if gt_js_t >= 0 and ex_js_t >= 0:
            lat["Js"].append(ex_js_t - gt_js_t)
        if gt_jd_t >= 0 and ex_jd_t >= 0:
            lat["Jd"].append(ex_jd_t - gt_jd_t)
        status = r["status"]
        rest = r.get("rest_step", r.get("success_t", -1))   # rec_s4_runner: success_t = place_rest step
        # failure type (§6) and object state at the failure moment
        if status == "place_rest":
            ftype, tf = None, None
        elif status == "drop":
            ftype, tf = "drop", (gt_jd_t if gt_jd_t >= 0 else T - 1)
        elif status in ("place", "place_open", "place_then_topple"):
            ftype, tf = "misplace", T - 1
        elif gt_js_t >= 0:
            ftype, tf = "stall", gt_js_t
        else:
            ftype, tf = ("stall_timeout" if held[-1] else "timeout_other"), T - 1
        ostate = None
        if ftype:
            # drops: the settled state at the end of the trace (runner --s4_post_done keeps simulating after the drop;
            # without it the last frame can be mid-fall)
            ts = T - 1 if ftype == "drop" else tf
            ostate = "holding" if held[ts] else ("standing" if up[ts] >= UP_THR else "toppled")
        placed_gt = status in ("place", "place_open", "place_rest") and up[-1] >= UP_THR
        eps.append({"seed": seed, "status": status, "s4_steps": T, "rest_step": rest, "ftype": ftype, "ostate": ostate,
                    "js_gt_t": gt_js_t, "js_exec_t": ex_js_t, "jd_gt_t": gt_jd_t, "jd_exec_t": ex_jd_t,
                    "j4_gt": "placed" if placed_gt else "not_placed", "j4_t": T - 1})
    n = len(eps)
    print(f"[2a] {a.run}: S4 episodes {n}")
    for lim in (2000, 3000, 6000):
        k = sum(1 for e in eps if e["status"] == "place_rest" and 0 <= e["rest_step"] < lim)
        lo, hi = wilson(k, n)
        print(f"  S4 success within {lim}: {k}/{n} = {100 * k / max(1, n):.1f}% [{lo:.1f}, {hi:.1f}]")
    print(f"  status {dict(collections.Counter(e['status'] for e in eps))}")
    F = [e for e in eps if e["ftype"]]
    tab = collections.defaultdict(collections.Counter)
    for e in F:
        tab[e["ftype"]][e["ostate"]] += 1
    recv = sum(1 for e in F if e["ostate"] in ("holding", "standing"))
    print(f"  failures {len(F)}: {({k: dict(v) for k, v in tab.items()})}; recoverable {recv}/{len(F)}")
    for pt, cm_ in (("Js", conf["Js"]["exec"]), ("Jd", conf["Jd"]["exec"])):
        tp, fn = cm_[(True, True)], cm_[(True, False)]
        tn, fp = cm_[(False, False)], cm_[(False, True)]
        rp, rn = tp / max(1, tp + fn), tn / max(1, tn + fp)
        print(f"  {pt} exec vs GT per check: TP {tp} FN {fn} TN {tn} FP {fp}  recall+ {rp:.3f} recall- {rn:.3f} "
              f"bal.acc {(rp + rn) / 2:.3f}; first-detection latency exec-GT median "
              f"{np.median(lat[pt]) if lat[pt] else '-'} (n={len(lat[pt])})")
    js_eps = sum(1 for e in eps if e["js_gt_t"] >= 0)
    print(f"  episodes with a GT stall (Js) {js_eps}; with a GT drop before release {sum(1 for e in eps if e['jd_gt_t'] >= 0)}")
    if a.json:
        json.dump({"run": a.run, "episodes": eps, "conf": {k: {kk: {str(x): y for x, y in v.items()} for kk, v in d.items()}
                                                          for k, d in conf.items()}}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
