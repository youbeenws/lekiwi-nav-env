#!/usr/bin/env python3
"""Exp1: what "broken" episodes are (no-detection success -> detection-arm failure), and steps split by outcome.

For every condition and detection arm, paired with the no-detection arm on the same seeds:
  rescued = none fails, arm succeeds;  broken = none succeeds, arm fails.
Each broken seed is classified from the NO-DETECTION trace after the arm's first failure decision t1 (the traces are
bitwise equal up to t1, §3 pairing check):
  false_alarm       the arm's first decision was wrong by GT (bottle still held/fine at t1)
  regrasp_reopen    at t1 the bottle was not held; the policy re-opened the gripper and grasped again -> success
  caught_no_reopen  at t1 not held; the policy got it held again without re-opening (slipping bottle caught,
                    or a closure still in progress when the judge fired)
  other             anything else (listed)
Steps: mean steps used for successes and failures separately. No-detection failures are counted at the full budget
(their toppled stop is a compute shortcut); the detection arms' failure steps = the time to notice the failure and
end the episode.
"""
import argparse
import glob
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "thesis", "results")
TR = os.path.join(REPO, "thesis", "data", "traces")
BUDGET = 4200
OPEN = 0.65 + 0.1          # rec_runner: grip > GTHR + 0.1 counts as re-opened (GTHR = grasp_gripper_threshold 0.65)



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
    R = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            R[r["seed"]] = r
    return R if complete(p, len(R)) else None     # arms still running are left out


def first_decision(r):
    """t1 and whether it was a false alarm: the first failure decision (Jd dropped / J1 fail)."""
    for e in r["events"]:
        if (e["pt"] == "Jd" and e.get("dec") == "dropped") or (e["pt"] == "J1" and e.get("dec") == "fail"):
            fa = e.get("gt") in ("ok", "held")
            return e["t"], fa, e["pt"]
    return None, None, None


def trace(run, seed):
    p = os.path.join(TR, run, f"{seed}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {str(c): z["data"][:, i] for i, c in enumerate(z["cols"])}


def classify(none_run, seed, t1, fa):
    if fa:
        return "false_alarm"
    T = trace(none_run, seed)
    if T is None:
        return "other(no trace)"
    t = T["t"].astype(int)
    after = t >= t1
    good, grip = T["good"][after] > 0.5, T["grip"][after]
    if len(good) == 0:
        return "other(trace ends before t1)"
    if good[0]:
        return "other(held at t1)"
    reopen = np.flatnonzero(grip > OPEN)
    regain = np.flatnonzero(good)
    if len(regain) == 0:
        return "other(never held again)"
    return "regrasp_reopen" if len(reopen) and reopen[0] < regain[0] else "caught_no_reopen"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="c0,c1,c2,c3")
    ap.add_argument("--arms", default="gt,exec,vlm,fusion")
    ap.add_argument("--json", default=os.path.join(RES, "exp1_broken.json"))
    ap.add_argument("--md", default=os.path.join(RES, "exp1_broken.md"))
    a = ap.parse_args()
    out, md1, md2 = {}, [], []
    md1.append("| cond | arm | rescued | broken | false alarm | re-opened and re-grasped | caught without re-opening | other |")
    md1.append("|---|---|---|---|---|---|---|---|")
    md2.append("| cond | arm | success: n, mean steps to success | failure: n, mean steps used | all: mean steps |")
    md2.append("|---|---|---|---|---|")
    for c in a.conds.split(","):
        N = load(f"e1_{c}_none")
        if N is None:
            continue
        for arm in ["none"] + a.arms.split(","):
            R = N if arm == "none" else load(f"e1_{c}_{arm}")
            if R is None:
                continue
            S = [r for r in R.values() if r["success"]]
            F = [r for r in R.values() if not r["success"]]
            fs = [BUDGET if arm == "none" else r["steps"] for r in F]
            ss = [r["success_t"] if r.get("success_t", -1) >= 0 else r["steps"] for r in S]
            allm = np.mean(ss + fs)
            md2.append(f"| {c.upper()} | {arm} | {len(S)}, {np.mean(ss):.0f} | {len(F)}, {np.mean(fs):.0f}"
                       f"{' (full budget)' if arm == 'none' else ''} | {allm:.0f} |")
            if arm == "none":
                continue
            common = sorted(set(N) & set(R))
            rescued = [s for s in common if not N[s]["success"] and R[s]["success"]]
            broken = [s for s in common if N[s]["success"] and not R[s]["success"]]
            cls = {}
            for s in broken:
                t1, fa, pt = first_decision(R[s])
                k = "other(no decision)" if t1 is None else classify(f"e1_{c}_none", s, t1, fa)
                cls.setdefault(k, []).append({"seed": s, "t1": t1, "pt": pt, "arm_status": R[s]["status"]})
            oth = {k: len(v) for k, v in cls.items() if k.startswith("other")}
            nb = max(1, len(broken))
            f = lambda k: f"{len(cls.get(k, []))} ({100 * len(cls.get(k, [])) / nb:.0f}%)"  # noqa: E731
            md1.append(f"| {c.upper()} | {arm} | {len(rescued)} | {len(broken)} | {f('false_alarm')} | "
                       f"{f('regrasp_reopen')} | {f('caught_no_reopen')} | {sum(oth.values())}"
                       f"{' ' + str(oth) if oth else ''} |")
            out[f"{c}_{arm}"] = {"rescued": len(rescued), "broken": len(broken), "classes": cls}
    txt = ("Broken episodes (no-detection success -> arm failure), classified from the no-detection trace after the "
           "arm's first failure decision:\n\n" + "\n".join(md1) +
           "\n\nSteps by outcome (no-detection failures at the full budget 4200; detection-arm failure steps = time "
           "to notice the failure and end the episode):\n\n" + "\n".join(md2) + "\n")
    open(a.md, "w").write(txt)
    json.dump(out, open(a.json, "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
