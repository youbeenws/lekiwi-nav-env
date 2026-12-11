#!/usr/bin/env python3
"""Exp1b parameters on calibration seeds (paper §7, recovery actions).

K (backtrack length): the best of the queued backtrack runs {0.5m, m, 2m} by success (held >= 200); ties broken by
held >= 15, then by the run closest to m. All three results are printed (the paper reports them all).

r_thr (select): seeds common to the chosen backtrack run and the GT restart run. At a seed's first recovery decision
(J3 = standing) both runs are identical, so the select rule's choice there can be scored with the outcome of the run
whose action it picks: backtrack if sel_dist <= r_thr and |sel_bearing| <= 0.5, else restart. (Later recoveries of the
same episode are approximated by that run too.) Candidates: midpoints between consecutive sorted sel_dist values, plus
the two ends. Maximise composite successes; ties go to the smallest r_thr (restart is the default action).
Usage: fit_exp1b_params.py --bt e1cal_c0_bt25 e1cal_c0_bt51 e1cal_c0_bt102 --m 51 --restart e1cal_c0_gt2
Writes thesis/configs/exp1b_params.json."""
from __future__ import annotations

import argparse
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(name):
    return {r["seed"]: r for r in (json.loads(l) for l in open(os.path.join(REPO, "thesis", "results", f"{name}.jsonl")))}


def first_rec_j3(r):
    """The J3 event that started the first recovery (it carries the select features)."""
    for e in r["events"]:
        if e["pt"] == "J3" and "sel_dist" in e:
            return e
    return None


def held15(r):
    return bool(r.get("hold15", r.get("max_good_run", 0) >= 15))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bt", nargs="+", required=True)
    ap.add_argument("--m", type=float, required=True, help="median steps from gripper close to failure decision")
    ap.add_argument("--restart", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "thesis", "configs", "exp1b_params.json"))
    a = ap.parse_args()

    runs = {n: load(n) for n in a.bt}
    rows = []
    for n, R in runs.items():
        k = int(n.rsplit("bt", 1)[1])
        succ = sum(r["success"] for r in R.values())
        h15 = sum(held15(r) for r in R.values())
        rows.append({"run": n, "K": k, "n": len(R), "success": succ, "held15": h15})
        print(f"{n}: K={k} success {succ}/{len(R)}  held>=15 {h15}/{len(R)}")
    best = max(rows, key=lambda x: (x["success"] / x["n"], x["held15"] / x["n"], -abs(x["K"] - a.m)))
    print(f"K = {best['K']} ({best['run']})")

    B, Rr = runs[best["run"]], load(a.restart)
    common = sorted(set(B) & set(Rr))
    cases = []
    mismatch = 0
    for s in common:
        e = first_rec_j3(Rr[s])
        eb = first_rec_j3(B[s])
        if e is None:
            continue
        if eb is None or abs(eb["sel_dist"] - e["sel_dist"]) > 1e-4 or eb["t"] != e["t"]:
            mismatch += 1
        cases.append((s, e["sel_dist"], e["sel_bearing"], bool(B[s]["success"]), bool(Rr[s]["success"])))
    base = {s: bool(Rr[s]["success"]) for s in common}
    ds = sorted({c[1] for c in cases})
    cands = [0.0] + [(x + y) / 2 for x, y in zip(ds[:-1], ds[1:])] + ([ds[-1] + 0.01] if ds else [])

    def score(r):
        tot = dict(base)
        nb = 0
        for s, d, b, sb, sr in cases:
            if d <= r and abs(b) <= 0.5:
                tot[s] = sb
                nb += 1
        return sum(tot.values()), nb

    scored = [(r, *score(r)) for r in cands]
    best_s = max(x[1] for x in scored)
    r_thr = min(x[0] for x in scored if x[1] == best_s)
    print(f"common seeds {len(common)}; recoveries from a standing first failure {len(cases)} "
          f"(first-decision mismatch between runs: {mismatch})")
    print(f"restart only {sum(base.values())}/{len(common)};  backtrack only (on those cases) "
          f"{sum(base.values()) - sum(c[4] for c in cases) + sum(c[3] for c in cases)}/{len(common)}")
    for s, d, b, sb, sr in sorted(cases, key=lambda c: c[1]):
        print(f"  seed {s}: sel_dist {d:.3f} bearing {b:+.2f} | backtrack {'S' if sb else '-'} restart {'S' if sr else '-'}")
    for r, sc, nb in scored:
        print(f"  r_thr {r:.4f}: composite {sc}/{len(common)} ({nb} -> backtrack)")
    print(f"r_thr = {r_thr:.4f}")
    json.dump({"bt_k": best["K"], "bt_runs": rows, "m": a.m, "sel_r": round(r_thr, 4), "sel_fit": {
        "bt_run": best["run"], "restart_run": a.restart, "n_common": len(common), "n_cases": len(cases),
        "first_decision_mismatch": mismatch, "composite_best": best_s,
        "grid": [{"r": round(r, 4), "success": sc, "n_backtrack": nb} for r, sc, nb in scored]}},
        open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
