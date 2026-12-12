"""Deployed S4 policy (55D BC + ResiP v25) vs the thesis S4 policy (BC v4) on the same test seeds, Exp2a protocol
(rec_s4_runner, judge none, --cf_quant 0.1, budget 6000).

1. Same hand-off: the S2 part does not depend on the S4 policy, so the S2 attempt records must match and the first
   S4 trace row (the hand-off state) must be equal on every column except `cf` (raw contact sum, last-digit noise).
2. Paired success: rescued (thesis only) / broken (deployed only), exact McNemar; Wilson CIs.
Usage: python thesis/scripts/compare_s4_baseline.py [--base e2a_base_s4] [--new e2a_s4] [--json out.json]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "thesis", "scripts"))
from analyze_rec import mcnemar_exact, wilson  # noqa: E402


def load(run):
    return {r["seed"]: r for r in map(json.loads, open(os.path.join(REPO, "thesis", "results", f"{run}.jsonl")))}


def first_row(run, seed):
    z = np.load(os.path.join(REPO, "thesis", "data", "traces", run, f"{seed}.npz"))
    c = [str(x) for x in z["cols"]]
    return z["data"][0], c


ap = argparse.ArgumentParser()
ap.add_argument("--base", default="e2a_base_s4")
ap.add_argument("--new", default="e2a_s4")
ap.add_argument("--json", default="")
a = ap.parse_args()
B, N = load(a.base), load(a.new)
seeds = sorted(set(B) & set(N))
s2_same = hand_same = 0
diffs = []
for s in seeds:
    ok2 = [x.get("s2_steps") for x in B[s].get("s2_attempts") or []] == [x.get("s2_steps") for x in N[s].get("s2_attempts") or []]
    rb, c = first_row(a.base, s)
    rn, cn = first_row(a.new, s)
    keep = [j for j, n in enumerate(c) if n != "cf"]
    okh = c == cn and bool(np.all(rb[keep] == rn[keep]))
    s2_same += ok2
    hand_same += okh
    if not (ok2 and okh):
        diffs.append(s)
sb = np.array([bool(B[s]["success"]) for s in seeds])
sn = np.array([bool(N[s]["success"]) for s in seeds])
both, base_only, new_only = int((sb & sn).sum()), int((sb & ~sn).sum()), int((~sb & sn).sum())
p = mcnemar_exact(new_only, base_only)
n = len(seeds)
out = {"base": a.base, "new": a.new, "n": n, "s2_same": s2_same, "handoff_same": hand_same, "mismatch_seeds": diffs,
       "base_success": int(sb.sum()), "new_success": int(sn.sum()), "base_ci": wilson(int(sb.sum()), n),
       "new_ci": wilson(int(sn.sum()), n), "both": both, "new_only": new_only, "base_only": base_only, "p": p,
       "base_status": {}, "new_status": {}}
for k, R in (("base_status", B), ("new_status", N)):
    for s in seeds:
        out[k][R[s]["status"]] = out[k].get(R[s]["status"], 0) + 1
print(f"[s4base] seeds {n}: S2 records same {s2_same}/{n}, hand-off state same {hand_same}/{n}"
      + (f" (mismatch {diffs})" if diffs else ""))
print(f"  {a.base}: {sb.sum()}/{n} = {100 * sb.mean():.1f}% [{out["base_ci"][0]:.1f}, {out["base_ci"][1]:.1f}]  status {out['base_status']}")
print(f"  {a.new}: {sn.sum()}/{n} = {100 * sn.mean():.1f}% [{out["new_ci"][0]:.1f}, {out["new_ci"][1]:.1f}]  status {out['new_status']}")
print(f"  both {both}, thesis only {new_only}, deployed only {base_only}; exact McNemar p = {p:.3g}")
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
