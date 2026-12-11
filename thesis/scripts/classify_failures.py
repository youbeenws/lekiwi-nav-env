"""paper.md §6 failure taxonomy + object state at failure + recoverable ratio, from runner traces (GT, offline).

Usage: python thesis/scripts/classify_failures.py <run_name> [--results thesis/results/<run_name>.jsonl]
Reads thesis/data/traces/<run_name>/<seed>.npz (runner --trace) and the run's JSONL.

S2 attempt failure types (§6):
  approach_topple  object toppled before the gripper ever closed
  grasp_fail       gripper closed, good_hold never reached
  lift_drop        good_hold reached, then lost (attempt not a success)
  timeout          gripper never closed within the attempt limit
Failure moment t_f (GT stand-in for the judge point; documented in STATUS):
  approach_topple / timeout: end of attempt
  grasp_fail: first step at which the gripper has stayed closed W_CLOSE steps without good_hold (else end)
  lift_drop:  first hold break (good off >= BREAK_MIN steps) after the first hold, + JD_LAT steps (else end)
Object state at t_f: holding (good) / standing (upright >= UP_THR) / toppled.
S4 failure types: stall_timeout (still holding at the end), drop (status drop), misplace (placed/open, not rested).
Recoverable ratio = (holding + standing) / failures.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

GRIP_CLOSED = 0.65   # env.cfg.grasp_gripper_threshold
UP_THR = 0.7         # upright (object up-axis z) below this = toppled (~45 deg)
W_CLOSE = 30
BREAK_MIN = 5
JD_LAT = 30

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def col(d, cols, name):
    return d[:, cols.index(name)]


def state_at(d, cols, t):
    t = min(max(t, 0), len(d) - 1)
    if col(d, cols, "good")[t] > 0.5:
        return "holding"
    return "standing" if col(d, cols, "upright")[t] >= UP_THR else "toppled"


def classify_s2_attempt(d, cols, status):
    grip, good = col(d, cols, "grip"), col(d, cols, "good") > 0.5
    # the S2 reset pose has the gripper at 0 rad (< GRIP_CLOSED): a closure only counts after the gripper has opened
    opened = np.maximum.accumulate(grip > GRIP_CLOSED + 0.1)
    closed = (grip < GRIP_CLOSED) & opened
    end = len(d) - 1
    xy0 = d[0, [cols.index("obj_x"), cols.index("obj_y")]]
    if status == "success":
        return None
    close_idx = np.flatnonzero(closed)
    hold_idx = np.flatnonzero(good)
    if close_idx.size == 0:
        ftype = "approach_topple" if status == "topple" else "timeout"
        tf = end
    elif hold_idx.size == 0:
        ftype = "grasp_fail"
        tf = end
        run = 0
        for t in range(close_idx[0], len(d)):
            run = run + 1 if (closed[t] and not good[t]) else 0
            if run >= W_CLOSE:
                tf = t
                break
    else:
        ftype = "lift_drop"
        tf = end
        off = 0
        for t in range(hold_idx[0], len(d)):
            off = off + 1 if not good[t] else 0
            if off >= BREAK_MIN:
                tf = min(t - BREAK_MIN + 1 + JD_LAT, end)
                break
    xyf = d[tf, [cols.index("obj_x"), cols.index("obj_y")]]
    return {"type": ftype, "t_f": int(tf), "state": state_at(d, cols, tf), "final_state": state_at(d, cols, end),
            "disp": round(float(np.linalg.norm(xyf - xy0)), 3),
            "close_to_fail": (int(tf - close_idx[0]) if close_idx.size else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    res = a.results or os.path.join(REPO, "thesis", "results", f"{a.run}.jsonl")
    recs = {r["seed"]: r for r in map(json.loads, open(res))}
    tdir = os.path.join(REPO, "thesis", "data", "traces", a.run)
    s2_fail, s4_fail = [], []
    for f in sorted(glob.glob(os.path.join(tdir, "*.npz"))):
        z = np.load(f)
        d, cols = z["data"], list(z["cols"])
        seed = int(os.path.basename(f)[:-4])
        r = recs.get(seed)
        if r is None:
            continue
        ph, att = col(d, cols, "phase"), col(d, cols, "attempt")
        s2_rows = (ph == 1) | (ph == 2)
        attempts = r.get("s2_attempts") or [{"attempt": 0, "s2_status": r.get("s2_status")}]
        for at in attempts:
            m = s2_rows & (att == at["attempt"])
            if not m.any():
                continue
            c = classify_s2_attempt(d[m], cols, at["s2_status"])
            if c:
                s2_fail.append({"seed": seed, "attempt": at["attempt"], **c})
        if r.get("mode") == "s2s4" and r.get("status") not in (None, "place_rest", "s2_exhausted"):
            m4 = ph == 3
            if m4.any():
                d4 = d[m4]
                stt = r["status"]
                ftype = {"drop": "drop", "timeout": "stall_timeout"}.get(stt, "misplace")
                end = len(d4) - 1
                holding = col(d4, cols, "cf")[end] > 0.55 and col(d4, cols, "grip")[end] < GRIP_CLOSED
                stt_end = "holding" if holding else ("standing" if col(d4, cols, "upright")[end] >= UP_THR else "toppled")
                s4_fail.append({"seed": seed, "type": ftype, "state": stt_end})
    out = {"run": a.run, "UP_THR": UP_THR, "W_CLOSE": W_CLOSE, "BREAK_MIN": BREAK_MIN, "JD_LAT": JD_LAT}
    for name, F in (("S2", s2_fail), ("S4", s4_fail)):
        if not F:
            continue
        n = len(F)
        st = collections.Counter(x["state"] for x in F)
        rec = st["holding"] + st["standing"]
        table = collections.defaultdict(collections.Counter)
        for x in F:
            table[x["type"]][x["state"]] += 1
        out[name] = {"failures": n, "state": dict(st), "recoverable": rec, "recoverable_ratio": round(rec / n, 3),
                     "by_type": {k: dict(v) for k, v in table.items()}}
        print(f"[{name}] failures={n} state={dict(st)} recoverable={rec}/{n} = {rec / n:.1%}")
        for k, v in sorted(table.items()):
            print(f"    {k:16s} {sum(v.values()):4d}  {dict(v)}")
    ctf = [x["close_to_fail"] for x in s2_fail if x.get("close_to_fail") is not None]
    if ctf:
        out["S2_close_to_fail_median"] = float(np.median(ctf))
        print(f"[S2] steps from first gripper close to failure moment: median {np.median(ctf):.0f} (n={len(ctf)})")
    os.makedirs(os.path.join(REPO, "thesis", "results", "failures"), exist_ok=True)
    with open(os.path.join(REPO, "thesis", "results", "failures", f"{a.run}.json"), "w") as fh:
        json.dump({**out, "s2_detail": s2_fail, "s4_detail": s4_fail}, fh, indent=1)


if __name__ == "__main__":
    main()
