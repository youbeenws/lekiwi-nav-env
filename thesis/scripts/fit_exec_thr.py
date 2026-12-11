"""Fit the non-GT S2 end trigger (J1 point) and the ExecFeedback judge thresholds on calibration traces (paper §7.3:
thresholds from calibration seeds only).

Usage: python thesis/scripts/fit_exec_thr.py <trace_dir of a runner.py s2only run> [--att_limit 1400]
Writes thesis/configs/j1_trigger.json and thesis/configs/exec_thr.json, prints the fitted rules and their
calibration accuracy.

Trigger (non-GT): measured gripper < 0.65 (env grasp threshold) and the arm static (max |joint vel| < vel_tol) within
pose_tol (L-inf, rad) of the lift pose for n_static consecutive steps, else the attempt limit. The lift pose = median
arm pose over the last GT-held steps (hold run >= 180) of successful attempts (the S2 policy keeps
lifting for ~150-180 steps after the grasp, so earlier hold steps are mid-motion). Joint velocity = finite difference / 0.04 s.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DT = 0.04
GTHR = 0.65
W = 5


def load(trace_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(trace_dir, "*.npz"))):
        z = np.load(f)
        d, c = z["data"], list(z["cols"])
        ph, att = d[:, c.index("phase")], d[:, c.index("attempt")]
        for a in np.unique(att[ph == 1]):
            m = (ph == 1) & (att == a)
            dd = d[m]
            g = lambda n: dd[:, c.index(n)]  # noqa: E731
            arm = np.stack([g(f"arm{j}") for j in range(5)], 1)
            vel = np.vstack([np.zeros((1, 5)), np.diff(arm, axis=0) / DT])
            good = g("good") > 0.5
            run = np.zeros(len(good), int)
            r = 0
            for i, x in enumerate(good):
                r = r + 1 if x else 0
                run[i] = r
            out.append({"seed": os.path.basename(f)[:-4], "att": int(a), "arm": arm, "vel": vel, "grip": g("grip"),
                        "tgt": g("grip_tgt"), "cf": g("cf"), "good": good, "run": run, "up": g("upright"),
                        "success": bool((run >= 200).any())})
    return out


def roll_mean(x, w=W):
    c = np.cumsum(np.r_[0.0, x])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def trigger_t(A, lift, pose_tol, vel_tol, n_static, att_limit):
    ok = (A["grip"] < GTHR) & (np.abs(A["arm"] - lift).max(1) < pose_tol) & (np.abs(A["vel"]).max(1) < vel_tol)
    r = 0
    for i, x in enumerate(ok):
        r = r + 1 if x else 0
        if r >= n_static:
            return i, False
    return min(len(ok), att_limit) - 1, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--att_limit", type=int, default=1400)
    a = ap.parse_args()
    atts = load(a.trace_dir)
    succ = [A for A in atts if A["success"]]
    lift = np.median(np.concatenate([A["arm"][A["run"] >= 180] for A in succ]), 0)
    print(f"attempts {len(atts)}  successful {len(succ)}  lift pose {np.round(lift, 3).tolist()}")

    # trigger: among successes, fire before GT success (run 200) with the hold already on; prefer early firing
    best = None
    for pose_tol, vel_tol, n_static in itertools.product([0.1, 0.15, 0.25, 0.35], [0.1, 0.2, 0.3, 0.5], [5, 10, 20]):
        hit, lat, fails_fire = 0, [], 0
        for A in atts:
            ti, lim = trigger_t(A, lift, pose_tol, vel_tol, n_static, a.att_limit)
            if A["success"]:
                ts = int(np.argmax(A["run"] >= 200))
                if not lim and ti < ts and A["good"][ti]:
                    hit += 1
                    lat.append(ti - int(np.argmax(A["good"])))
            elif not lim:
                fails_fire += 1
        score = hit / max(1, len(succ))
        key = (round(score, 3), -np.median(lat) if lat else -1e9)
        if best is None or key > best[0]:
            best = (key, pose_tol, vel_tol, n_static, hit, fails_fire, np.median(lat) if lat else None)
    _, pose_tol, vel_tol, n_static, hit, ff, lat = best
    print(f"trigger: pose_tol={pose_tol} vel_tol={vel_tol} n_static={n_static}: fires while held before GT success "
          f"in {hit}/{len(succ)} successful attempts (median {lat} steps after first hold); fires early (not at the "
          f"limit) in {ff}/{len(atts) - len(succ)} failed attempts")
    trig = {"lift_pose": [round(float(x), 4) for x in lift], "pose_tol": pose_tol, "vel_tol": vel_tol, "n_static": n_static,
            "fit_on": a.trace_dir}

    # J1 samples at the trigger
    X1, y1 = [], []
    Xd, yd = [], []
    for A in atts:
        ti, lim = trigger_t(A, lift, pose_tol, vel_tol, n_static, a.att_limit)
        blk = roll_mean(A["grip"] - A["tgt"])
        cfm = roll_mean(A["cf"])
        X1.append((blk[ti], A["grip"][ti], cfm[ti]))
        y1.append(bool(A["good"][ti]))
        # Jd checks (rec_runner): every 10 steps once the gripper has been measured closed (after opening) for
        # >= 30 steps, while it stays closed, until GT success / end. GT "dropped" = good_hold off >= 5 steps.
        opened = np.maximum.accumulate(A["grip"] > GTHR + 0.1)
        end = int(np.argmax(A["run"] >= 200)) if A["success"] else len(A["good"])
        crun, off, wk = 0, 0, 0
        for i in range(end):
            off = 0 if A["good"][i] else off + 1
            if opened[i] and A["grip"][i] < GTHR:
                crun += 1
            elif A["grip"][i] > GTHR + 0.1:
                crun = 0
            if crun >= 30:
                wk = 1 if crun == 30 else wk + 1
                if wk % 10 == 0:
                    Xd.append((blk[i], A["grip"][i], cfm[i]))
                    yd.append(off >= 5)
    X1, y1, Xd, yd = np.array(X1), np.array(y1), np.array(Xd), np.array(yd)
    print(f"J1 samples {len(y1)} (held {y1.sum()})   Jd samples {len(yd)} (dropped {yd.sum()})")

    def bacc(pred, y):
        tp = (pred & y).sum() / max(1, y.sum())
        tn = (~pred & ~y).sum() / max(1, (~y).sum())
        return 0.5 * (tp + tn), tp, tn

    bl = np.unique(np.round(np.r_[X1[:, 0], Xd[:, 0] if len(Xd) else []], 3))
    gl = np.unique(np.round(np.r_[X1[:, 1], Xd[:, 1] if len(Xd) else []], 2))
    bgrid = np.quantile(bl, np.linspace(0, 1, 60)) if len(bl) else [0.0]
    ggrid = np.r_[-1.0, np.quantile(gl, np.linspace(0, 0.6, 30))] if len(gl) else [-1.0]
    best1 = max(((bacc((X1[:, 0] > b) & (X1[:, 1] > g), y1), b, g) for b in bgrid for g in ggrid), key=lambda z: z[0][0])
    (ba1, tp1, tn1), b1, g1 = best1
    print(f"J1 exec: held iff block_mean > {b1:.4f} and grip > {g1:.3f}: balanced acc {ba1:.3f} "
          f"(held recall {tp1:.3f}, fail recall {tn1:.3f})")
    if len(yd) and yd.any():
        bestd = max(((bacc((Xd[:, 0] < b) | (Xd[:, 1] < g), yd), b, g) for b in bgrid for g in ggrid), key=lambda z: z[0][0])
        (bad, tpd, tnd), bd, gd = bestd
        print(f"Jd exec: dropped iff block_mean < {bd:.4f} or grip < {gd:.3f}: balanced acc {bad:.3f} "
              f"(drop recall {tpd:.3f}, ok recall {tnd:.3f})")
    else:
        bd, gd, bad = b1, -1.0, None
        print("Jd: no drop samples on calibration -> Jd thresholds = J1 block threshold")
    thr = {"j1_block": round(float(b1), 4), "j1_grip_min": round(float(g1), 3), "jd_block": round(float(bd), 4),
           "jd_grip_min": round(float(gd), 3), "use_contact": False, "cf_min": 0.55,
           "cal": {"j1_bacc": round(float(ba1), 3), "jd_bacc": None if bad is None else round(float(bad), 3),
                   "n_j1": int(len(y1)), "n_jd": int(len(yd))}, "fit_on": a.trace_dir}
    os.makedirs(os.path.join(REPO, "thesis", "configs"), exist_ok=True)
    json.dump(trig, open(os.path.join(REPO, "thesis", "configs", "j1_trigger.json"), "w"), indent=1)
    json.dump(thr, open(os.path.join(REPO, "thesis", "configs", "exec_thr.json"), "w"), indent=1)
    print("wrote thesis/configs/j1_trigger.json, exec_thr.json")


if __name__ == "__main__":
    main()
