#!/usr/bin/env python3
"""Paper tables for Exp1 / NoisyGT / Exp1b from whatever rec_runner arms exist (paper §5, §10 Phase 6).

Arms by name: e1_<c>_<judge> (judge: none, gt, exec, vlm, fusion), e1_c0_<nsym|nfa|nmiss><01|03> (NoisyGT),
e1b_<c>_<bt|sel>_<gt|exec> (Exp1b; its restart counterpart is e1_<c>_<judge>). Every arm is compared paired by seed
with the no-detection arm of its condition (rescued / broken / exact McNemar); Exp1b also with its restart arm.
Primary metric = success (held >= 200 within the budget); held >= 15 is auxiliary.

Secondary count "early" (STATUS decision 24): a Jd alarm with GT "ok" that is the episode's first decision and is
followed, in the no-detection arm's trace (identical up to that decision), by the GT drop criterion within 20 steps.
Writes thesis/results/exp1_tables.md and .json. Usage: make_exp1_tables.py [--prefix e1] [--out exp1_tables]"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_rec import hold15, mcnemar_exact, wilson  # noqa: E402

RES = os.path.join(REPO, "thesis", "results")
CONDS = ["c0", "c1", "c2", "c3"]
JUDGES = ["gt", "exec", "vlm", "fusion"]
NOISY = [f"{m}{p}" for m in ("nsym", "nfa", "nmiss") for p in ("01", "03")]
JD_OFF, EARLY_WIN, BUDGET = 5, 20, 4200
ALIAS: dict = {}     # --alias arm=run (e.g. to test on calibration runs)



def complete(jsonl_path, n_rows):
    """True when the run has all the episodes its config asked for (arms still running are left out of every table)."""
    cfg = jsonl_path[:-len(".jsonl")] + ".config.json"
    try:
        return n_rows >= int(json.load(open(cfg))["n"])
    except (OSError, KeyError, ValueError):
        return False

def load(name):
    p = os.path.join(RES, f"{ALIAS.get(name, name)}.jsonl")
    if not os.path.exists(p):
        return None
    R = {r["seed"]: r for r in (json.loads(l) for l in open(p) if l.strip())}
    return R if R and complete(p, len(R)) else None     # running arms are left out


def gt_drop_after(name, seed, t0):
    """First step >= t0 at which the GT drop criterion (good off for JD_OFF steps after being good) holds."""
    try:
        z = np.load(os.path.join(REPO, "thesis", "data", "traces", ALIAS.get(name, name), f"{seed}.npz"))
    except FileNotFoundError:
        return None
    c = [str(x) for x in z["cols"]]
    t, g = z["data"][:, c.index("t")], z["data"][:, c.index("good")] > 0.5
    off, was = 0, False
    for ti, gi in zip(t, g):
        was = was or gi
        off = 0 if gi else off + 1
        if ti >= t0 and was and off >= JD_OFF:
            return int(ti)
    return None


def row(name, R, base, base_name):
    n = len(R)
    k = sum(r["success"] for r in R.values())
    lo, hi = wilson(k, n)
    h = [hold15(os.path.join(RES, ALIAS.get(name, name) + ".jsonl"), r) for r in R.values()]
    out = {"arm": name, "n": n, "success": k, "sr": 100 * k / max(1, n), "ci": [round(lo, 1), round(hi, 1)],
           "held15": (100 * sum(h) / n) if (h and all(x is not None for x in h)) else None,
           # no-detection arm: its toppled-for-100-steps stop is a compute shortcut (a lying bottle can't succeed);
           # without detection a failure runs the whole budget, so failures count at BUDGET and nothing is saved
           "steps_mean": float(np.mean([r["steps"] if (r["success"] or not name.endswith("_none")) else BUDGET
                                        for r in R.values()])),
           "saved_mean": 0.0 if name.endswith("_none") else float(np.mean([r["saved"] for r in R.values()])),
           "n_rec": sum(r["n_rec"] for r in R.values()),
           "rec_ep_success": sum(1 for r in R.values() if r["n_rec"] > 0 and r["success"]),
           "rec_eps": sum(1 for r in R.values() if r["n_rec"] > 0)}
    alarms = early = fa_first = 0
    for s, r in R.items():
        dec = [e for e in r["events"] if e["pt"] in ("J1", "Jd") and e["dec"] in ("fail", "dropped")]
        for e in dec:
            if e["gt"] in ("held", "ok"):
                alarms += 1
        if dec and dec[0]["pt"] == "Jd" and dec[0]["gt"] == "ok":
            fa_first += 1
            td = gt_drop_after(base_name, s, dec[0]["t"]) if base_name else None
            if td is not None and td - dec[0]["t"] <= EARLY_WIN:
                early += 1
    out.update({"false_alarms": alarms, "fa_first_jd": fa_first, "early": early})
    calls = [len(r.get("vlm_calls") or []) for r in R.values()]   # over all episodes (an episode with no call counts 0)
    out["vlm_calls_per_ep"] = float(np.mean(calls)) if any(calls) else None
    if base is not None:
        common = sorted(set(R) & set(base))
        b = sum(1 for s in common if not base[s]["success"] and R[s]["success"])
        c = sum(1 for s in common if base[s]["success"] and not R[s]["success"])
        fa_cut = sum(1 for s in common if base[s]["success"] and not R[s]["success"] and any(
            e["pt"] in ("J1", "Jd") and e["gt"] in ("held", "ok") and e["dec"] in ("fail", "dropped")
            for e in R[s]["events"]))
        kb = sum(base[s]["success"] for s in common)
        ka = sum(R[s]["success"] for s in common)
        out.update({"paired_n": len(common), "delta_pp": 100 * (ka - kb) / max(1, len(common)), "rescued": b,
                    "broken": c, "broken_by_fa": fa_cut, "p": mcnemar_exact(b, c)})
        # steps, paired by seed (Wilcoxon signed-rank, paper §10); no-detection failures count at the full budget
        eff = lambda nm, r: r["steps"] if (r["success"] or not nm.endswith("_none")) else BUDGET  # noqa: E731
        da = np.array([eff(name, R[s]) for s in common], float)
        db = np.array([eff(base_name or "", base[s]) for s in common], float)
        from scipy.stats import wilcoxon
        out["steps_wilcoxon_p"] = float(wilcoxon(da, db).pvalue) if np.any(da != db) else 1.0
    return out


def fmt(r, vs=""):
    d = "" if "delta_pp" not in r else f"{r['delta_pp']:+.1f}"
    h = "-" if r["held15"] is None else f"{r['held15']:.0f}%"
    pc = "" if "p" not in r else f"{r['rescued']} / {r['broken']} ({r['broken_by_fa']})"
    p = "" if "p" not in r else f"{r['p']:.3g}"
    ws = "" if "steps_wilcoxon_p" not in r else f" (p {r['steps_wilcoxon_p']:.2g})"
    v = "-" if r["vlm_calls_per_ep"] is None else f"{r['vlm_calls_per_ep']:.1f}"
    return (f"| {r['arm']} | {r['n']} | {r['sr']:.1f}% [{r['ci'][0]}, {r['ci'][1]}] | {d} | {pc} | {p} | {h} | "
            f"{r['steps_mean']:.0f}{ws} | {r['saved_mean']:.0f} | {r['n_rec']} ({r['rec_ep_success']}/{r['rec_eps']}) | "
            f"{r['false_alarms']} ({r['early']} early) | {v} |")


HDR = ("| arm | N | success [95% CI] | Δ vs {vs} (pp) | rescued / broken (by false alarm) | McNemar p | held ≥ 15 | "
       "steps used (Wilcoxon p vs {vs}) | steps saved | recoveries (ep. success / ep. with rec.) | false alarms | VLM calls/ep |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|---|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp1_tables")
    ap.add_argument("--alias", default="", help="comma list arm=run")
    ap.add_argument("--res_out", default=RES, help="directory for the .md/.json output")
    a = ap.parse_args()
    ALIAS.update(dict(kv.split("=") for kv in a.alias.split(",") if kv))
    md, js = ["# Exp1 / NoisyGT / Exp1b tables (generated by thesis/scripts/make_exp1_tables.py; do not edit)", ""], {}
    md += ["## Exp1: judges per condition (restart), paired with the no-detection arm", "",
           f"Steps: per episode, mean over all episodes; the no-detection arm's failures count at the full budget "
           f"({BUDGET}; its early stop of toppled episodes is only a compute shortcut). Steps saved = budget - steps "
           f"on failed episodes, mean over all episodes.", ""]
    for c in CONDS:
        base_name = f"e1_{c}_none"
        base = load(base_name)
        if base is None:
            continue
        rows = [row(base_name, base, None, None)] + [row(f"e1_{c}_{j}", R, base, base_name) for j in JUDGES
                                                     if (R := load(f"e1_{c}_{j}")) is not None]
        js[c] = rows
        md += [f"### {c.upper()}", "", HDR.format(vs="none")] + [fmt(r) for r in rows] + [""]
    base = load("e1_c0_none")
    gt = load("e1_c0_gt")
    nrows = [row(f"e1_c0_{x}", R, base, "e1_c0_none") for x in NOISY if base is not None
             and (R := load(f"e1_c0_{x}")) is not None]
    if nrows:
        js["noisy"] = nrows
        md += ["## NoisyGT (C0, restart): error mode × rate, paired with the no-detection arm", "", HDR.format(vs="none")]
        md += [fmt(r) for r in nrows] + [""]
        if gt is not None:
            md += ["Same arms paired with the GT arm (cost of judge errors relative to a perfect judge):", "",
                   HDR.format(vs="GT")] + [fmt(row(f"e1_c0_{x}", load(f"e1_c0_{x}"), gt, "e1_c0_none")) for x in NOISY
                                           if load(f"e1_c0_{x}") is not None] + [""]
    b_rows = []
    for c in CONDS:
        for act in ("bt", "sel"):
            for j in ("gt", "exec"):
                R = load(f"e1b_{c}_{act}_{j}")
                rst = load(f"e1_{c}_{j}")
                if R is None or rst is None:
                    continue
                r = row(f"e1b_{c}_{act}_{j}", R, rst, f"e1_{c}_none")
                rec = [x for rr in R.values() for x in rr["recs"]]
                r["toppled_during_rec"] = sum(1 for rr in R.values() if rr["status"] == "toppled_during_recovery")
                r["rec_steps_mean"] = float(np.mean([x.get("steps", 0) for x in rec])) if rec else None
                b_rows.append(r)
    if b_rows:
        js["exp1b"] = b_rows
        md += ["## Exp1b: recovery action vs restart (same judge, same condition), paired with the restart arm", "",
               HDR.format(vs="restart")] + [fmt(r) for r in b_rows] + [""]
        md += ["| arm | toppled during recovery | mean recovery steps |", "|---|---|---|"]
        md += [f"| {r['arm']} | {r['toppled_during_rec']} | "
               f"{'-' if r['rec_steps_mean'] is None else round(r['rec_steps_mean'])} |" for r in b_rows] + [""]
    open(os.path.join(a.res_out, f"{a.out}.md"), "w").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(a.res_out, f"{a.out}.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
