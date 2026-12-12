#!/usr/bin/env python3
"""Offline estimate of a "wait T steps after the failure decision, then restart" arm, from existing Exp1 logs (no GPU).

The no-detection arm keeps running the policy after the point where a detection arm decides "failure", and the two
arms are bitwise equal up to that point (§3 pairing). So for each episode the no-detection trace shows what waiting
T steps would have done. Per seed, with t1 = the detection arm's first failure decision:
  no failure decision           -> the arm's own outcome (= no-detection outcome)
  bottle toppled at t1 (GT)     -> failure (both arms end it)
  otherwise, no-detection trace over (t1, t1 + T]:
    held again first            -> the no-detection arm's final outcome                         (assumption A)
    toppled first               -> failure
    neither (still standing)    -> restart at t1 + T; outcome = that seed's outcome in the detection arm,
                                   which restarted at t1 (immediate-restart outcome; restarts are a re-roll) (assumption B)
T = 0 reproduces the detection arm exactly (check printed).
Assumption A is pessimistic where the no-detection run later failed again: a grace arm would still detect and
restart that later failure.
"""
import argparse
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "thesis", "results")
TR = os.path.join(REPO, "thesis", "data", "traces")
UPRIGHT = 0.7



def complete(jsonl_path, n_rows):
    """True when the run has all the episodes its config asked for (arms still running are left out of every table)."""
    cfg = jsonl_path[:-len(".jsonl")] + ".config.json"
    try:
        return n_rows >= int(json.load(open(cfg))["n"])
    except (OSError, KeyError, ValueError):
        return False

def load(name):
    p = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(p):
        return None
    R = {r["seed"]: r for r in map(json.loads, (l for l in open(p) if l.strip()))}
    return R if complete(p, len(R)) else None     # arms still running are left out


def first_decision(r):
    for i, e in enumerate(r["events"]):
        if (e["pt"] == "Jd" and e.get("dec") == "dropped") or (e["pt"] == "J1" and e.get("dec") == "fail"):
            st = next((x.get("gt") for x in r["events"][i + 1:] if x["pt"] == "J3"), None)
            return e["t"], st
    return None, None


def after(run, seed, t1):
    z = np.load(os.path.join(TR, run, f"{seed}.npz"))
    c = [str(x) for x in z["cols"]]
    d = z["data"]
    m = d[:, c.index("t")] > t1
    return d[m, c.index("t")] - t1, d[m, c.index("good")] > 0.5, d[m, c.index("upright")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="c0,c1")
    ap.add_argument("--arms", default="gt,exec")
    ap.add_argument("--split_prefix", default="e1", help="e1 = test seeds, e1cal = calibration seeds")
    ap.add_argument("--Ts", default="0,25,50,75,100,125")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    Ts = [int(x) for x in a.Ts.split(",")]
    out = {}
    for c in a.conds.split(","):
        nn = f"{a.split_prefix}_{c}_none" if a.split_prefix == "e1" else f"{a.split_prefix}_{c}_none"
        N = load(nn)
        if N is None:
            continue
        for arm in a.arms.split(","):
            A = load(f"{a.split_prefix}_{c}_{arm}")
            if A is None:
                continue
            seeds = sorted(set(N) & set(A))
            rows = {T: {"held": 0, "toppled": 0, "standing": 0, "succ": 0} for T in Ts}
            n_cand = 0
            for s in seeds:
                t1, st = first_decision(A[s])
                if t1 is None or st == "toppled":
                    for T in Ts:
                        rows[T]["succ"] += int(A[s]["success"])
                    continue
                n_cand += 1
                dt, good, up = after(nn, s, t1)
                ih = np.flatnonzero(good)
                it = np.flatnonzero(up < UPRIGHT)
                th = dt[ih[0]] if len(ih) else np.inf
                tt = dt[it[0]] if len(it) else np.inf
                for T in Ts:
                    if th <= T and th < tt:
                        rows[T]["held"] += 1
                        rows[T]["succ"] += int(N[s]["success"])
                    elif tt <= T:
                        rows[T]["toppled"] += 1
                    else:
                        rows[T]["standing"] += 1
                        rows[T]["succ"] += int(A[s]["success"])
            n = len(seeds)
            arm_sr = 100 * sum(A[s]["success"] for s in seeds) / n
            none_sr = 100 * sum(N[s]["success"] for s in seeds) / n
            print(f"\n{c.upper()} {arm}: n={n}, arm {arm_sr:.1f}%, no detection {none_sr:.1f}%, "
                  f"episodes standing (or held) at the first decision: {n_cand}")
            print("   T | held again | toppled | still standing -> restart | est. success | vs arm (pp)")
            for T in Ts:
                r = rows[T]
                sr = 100 * r["succ"] / n
                print(f" {T:3d} | {r['held']:10d} | {r['toppled']:7d} | {r['standing']:25d} | {sr:11.1f}% | {sr - arm_sr:+.1f}")
                r["est_success_pct"] = sr
                r["delta_vs_arm_pp"] = sr - arm_sr
            assert abs(rows[Ts[0]]["est_success_pct"] - arm_sr) < 1e-9 or Ts[0] != 0, "T=0 must equal the arm"
            out[f"{c}_{arm}"] = {"n": n, "arm_pct": arm_sr, "none_pct": none_sr, "candidates": n_cand,
                                 "by_T": {str(T): rows[T] for T in Ts}}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
