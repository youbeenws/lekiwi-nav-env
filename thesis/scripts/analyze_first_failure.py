#!/usr/bin/env python3
"""Exp 1: first-failure analysis on a paired (no-detection arm, GT-judge arm) on the same seeds.

The runner is bitwise deterministic per seed and a judge changes nothing until its first failure decision, so up to
the GT arm's first failure decision (= its first J3 event: J3 is asked after every J1/Jd failure decision) both arms
are the same trajectory.

1. Pairing check: GT episodes with no failure decision must give the identical result (success, success time) in both
   arms, and the traces (physical columns) must be bitwise equal up to the first failure decision in every pair.
2. Failures of the no-detection arm split by the object state at the first failure decision:
   holding / standing (recoverable, paper §6) vs toppled (unrecoverable), and the topple time in the no-detection
   trace relative to that decision (toppled before it vs knocked over later by the policy that keeps running).
3. Recoverable ratio at the first failure, the resulting upper bound (no-detection successes + recoverable first
   failures), and what GT recovery did with the recoverable ones.

Usage: analyze_first_failure.py NONE.jsonl GT.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UP_THR = 0.7
# bitwise-compared columns; the contact-force magnitude "cf" is compared with a relative tolerance instead: its GPU
# reduction carries float32 rounding noise (~3e-7 relative) between processes that changes no decision or state
PHYS = (["grip", "grip_tgt"] + [f"arm{j}" for j in range(5)] + ["good", "objz", "upright", "obj_x", "obj_y",
        "base_x", "base_y", "yaw"] + [f"act{j}" for j in range(9)])


def wilson(k, n, z=1.96):
    if n == 0:
        return "0/0"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.1f}% [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"


def load(path):
    return {r["seed"]: r for r in map(json.loads, open(path))}


def trace(jsonl, seed):
    p = os.path.join(REPO, "thesis", "data", "traces", os.path.basename(jsonl)[:-6], f"{seed}.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return d["data"], [str(c) for c in d["cols"]]


def first_fail(r):
    return next((e for e in r["events"] if e["pt"] == "J3"), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("none")
    ap.add_argument("gt")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    N0, G0 = load(a.none), load(a.gt)
    seeds = sorted(set(N0) & set(G0))
    out = {"none": a.none, "gt": a.gt, "n_pairs": len(seeds)}
    print(f"pairs {len(seeds)}  ({os.path.basename(a.none)} vs {os.path.basename(a.gt)})")

    # ---- 1. pairing check ----
    nofire, nofire_same, tr_checked, tr_equal, tr_bad, cf_rel = 0, 0, 0, 0, [], 0.0
    for s in seeds:
        n, g = N0[s], G0[s]
        ff = first_fail(g)
        if ff is None:
            nofire += 1
            nofire_same += int(n["success"] == g["success"] and n["success_t"] == g["success_t"])
        tn, tg = trace(a.none, s), trace(a.gt, s)
        if tn is None or tg is None:
            continue
        cut = ff["t"] if ff else min(len(tn[0]), len(tg[0]))
        cut = min(cut, len(tn[0]), len(tg[0]))
        idx_n = [tn[1].index(c) for c in PHYS]
        idx_g = [tg[1].index(c) for c in PHYS]
        tr_checked += 1
        cn, cg = tn[0][:cut, tn[1].index("cf")], tg[0][:cut, tg[1].index("cf")]
        if cut:
            cf_rel = max(cf_rel, float(np.max(np.abs(cn - cg) / np.maximum(np.abs(cn), 1e-3))))
        if np.array_equal(tn[0][:cut][:, idx_n], tg[0][:cut][:, idx_g]):
            tr_equal += 1
        else:
            tr_bad.append(s)
    print(f"[pairing] GT episodes with no failure decision: {nofire}; identical result (success, success_t) in "
          f"both arms: {nofire_same}/{nofire}")
    print(f"[pairing] traces bitwise equal (physical columns) up to the first failure decision: {tr_equal}/{tr_checked}"
          + (f"  MISMATCH seeds {tr_bad[:10]}" if tr_bad else "") + f"; contact-force max relative difference {cf_rel:.1e}")
    out["pairing"] = {"nofire": nofire, "nofire_identical": nofire_same, "traces_checked": tr_checked,
                      "traces_equal": tr_equal, "mismatch": tr_bad, "cf_max_rel": cf_rel}

    # ---- 2. no-detection failures by state at the first failure decision ----
    S_none = sum(N0[s]["success"] for s in seeds)
    fails = [s for s in seeds if not N0[s]["success"]]
    print(f"\nno-detection arm: success {wilson(S_none, len(seeds))}; failures {len(fails)} "
          f"(status {dict(Counter(N0[s]['status'] for s in fails))})")
    rows = []
    for s in fails:
        ff = first_fail(G0[s])
        rec = {"seed": s, "none_status": N0[s]["status"], "gt_status": G0[s]["status"], "gt_success": G0[s]["success"]}
        if ff is None:
            rec["state"] = "no_decision"
            rows.append(rec)
            continue
        rec.update({"t1": ff["t"], "ftype": ff["ftype"], "state": ff["ostate"]})
        tn = trace(a.none, s)
        if tn is not None:
            up = tn[0][:, tn[1].index("upright")]
            down = np.where(up < UP_THR)[0]
            # start of the final toppled run (the one that ended the no-detection episode)
            t_top = None
            if len(down):
                k = len(down) - 1
                while k > 0 and down[k - 1] == down[k] - 1:
                    k -= 1
                t_top = int(down[k]) + 1          # trace row i = step t = i, events use t + 1
            rec["t_topple"] = t_top
            rec["up_at_t1"] = float(up[min(ff["t"], len(up)) - 1])
            rec["timing"] = ("never_toppled" if t_top is None else
                             "before_first_decision" if t_top <= ff["t"] else "after_first_decision")
        rows.append(rec)
    st = Counter(r["state"] for r in rows)
    tim = Counter(r.get("timing") for r in rows)
    ft = Counter((r.get("ftype"), r["state"]) for r in rows)
    print(f"  object state at the first failure decision: {dict(st)}")
    print(f"  final topple in the no-detection run vs the first failure decision: {dict(tim)}")
    print(f"  failure type x state: {dict(ft)}")
    cons = [r for r in rows if "up_at_t1" in r]
    agree = sum((r["up_at_t1"] < UP_THR) == (r["state"] == "toppled") for r in cons)
    print(f"  (check) no-detection trace upright at t1 agrees with the GT-arm state: {agree}/{len(cons)}")
    after = [r for r in rows if r.get("timing") == "after_first_decision"]
    if after:
        lag = np.array([r["t_topple"] - r["t1"] for r in after])
        print(f"  knocked over later: {len(after)} episodes; steps from the first failure decision to the topple "
              f"median {int(np.median(lag))}, range {int(lag.min())}-{int(lag.max())}")

    # ---- 3. recoverable ratio at the first failure, upper bound, GT recovery ----
    recov = [r for r in rows if r["state"] in ("holding", "standing")]
    n_dec = sum(r["state"] != "no_decision" for r in rows)
    print(f"\nrecoverable at the first failure decision (holding + standing): {wilson(len(recov), n_dec)}")
    ub = S_none + len(recov)
    print(f"upper bound (no-detection successes + recoverable first failures): {wilson(ub, len(seeds))}")
    resc = sum(r["gt_success"] for r in recov)
    print(f"GT restart on the recoverable ones: rescued {resc}/{len(recov)}; outcomes "
          f"{dict(Counter(r['gt_status'] for r in recov))}")
    # why the recoverable ones were not rescued (status of the GT arm + the failure that ended it)
    WHY = {"exhausted": "retries used up, bottle still standing", "terminated_toppled": "knocked over during a retry "
           "(by the policy)", "toppled_during_recovery": "toppled during the recovery motion",
           "recovery_timeout": "recovery motion did not arrive", "budget": "budget ran out"}
    lost = [r for r in recov if not r["gt_success"]]
    why = Counter()
    for r in lost:
        g = G0[r["seed"]]
        last = [e for e in g["events"] if e["pt"] == "J3"][-1]
        why[(WHY.get(g["status"], g["status"]), last.get("ftype"), last.get("ostate"))] += 1
        r["lost_why"] = WHY.get(g["status"], g["status"])
        r["last_ftype"], r["last_state"], r["gt_n_rec"] = last.get("ftype"), last.get("ostate"), g["n_rec"]
    print(f"not rescued {len(lost)}: " + "; ".join(f"{k[0]} [last failure {k[1]}, {k[2]}] x{v}" for k, v in
                                               sorted(why.items(), key=lambda kv: -kv[1])))
    S_gt = sum(G0[s]["success"] for s in seeds)
    broken = sum(N0[s]["success"] and not G0[s]["success"] for s in seeds)
    print(f"GT arm success {wilson(S_gt, len(seeds))}; broken (no-detection success -> GT failure) {broken}")
    out.update({"none_success": S_none, "failures": len(fails), "state_at_first": dict(st),
                "timing": {str(k): v for k, v in tim.items()},
                "ftype_state": {f"{k[0]}|{k[1]}": v for k, v in ft.items()},
                "recoverable_first": len(recov), "n_first_decisions": n_dec, "upper_bound": ub,
                "gt_rescued": resc, "not_rescued_why": {" | ".join(map(str, k)): v for k, v in why.items()},
                "gt_success": S_gt, "broken": broken, "rows": rows})
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
