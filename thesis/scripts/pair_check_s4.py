"""S4 pairing check: a detection run's per-step trace must equal the no-detection run (`e2a_s4`) bit for bit up to its
first recovery decision (deterministic per seed; the judge only reads state until it acts).

For each seed in <run>: rows before the first recovery start (recs[0].t) and before the reference's own end (its GT end
status, when it stops acting) are compared on
every trace column except `cf` (the raw contact-force sum, whose last float32 digit varies between runs; the
policy sees it rounded, --cf_quant 0.1; the Exp1 pairing check excludes it too). The S2 part (attempt count and steps) is compared from the records.
Usage: python thesis/scripts/pair_check_s4.py <run> [--ref e2a_s4]
"""
import argparse
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(run):
    return {r["seed"]: r for r in map(json.loads, open(os.path.join(REPO, "thesis", "results", f"{run}.jsonl")))}


def trace(run, seed):
    z = np.load(os.path.join(REPO, "thesis", "data", "traces", run, f"{seed}.npz"))
    return z["data"], [str(c) for c in z["cols"]]


ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--ref", default="e2a_s4")
a = ap.parse_args()
R, F = load(a.run), load(a.ref)
ok = bad = 0
for seed, r in sorted(R.items()):
    f = F.get(seed)
    if f is None:
        print(f"{seed}: not in {a.ref}")
        continue
    s2_same = [x.get("s2_steps") for x in r.get("s2_attempts") or []] == [x.get("s2_steps") for x in f.get("s2_attempts") or []]
    d, c = trace(a.run, seed)
    e, ce = trace(a.ref, seed)
    assert c == ce, "trace columns differ"
    cut = min(len(d), len(e))
    recs = r.get("recs") or []
    if recs:
        cut = min(cut, int(recs[0]["t"]) - 1)
    # the reference (judge none) stops acting at its GT end status (eval_s3 action[done] = 0) and records the J3s4 /
    # J4end point 60 settle steps later; a detection arm keeps acting until its own 10-step check, so compare only
    # up to the reference's end
    ends = [int(e["t"]) - 60 for e in f.get("events") or [] if e.get("pt") in ("J3s4", "J4end")]
    if ends:
        cut = min(cut, min(ends) - 1)
    keep = [j for j, n in enumerate(c) if n != "cf"]
    x, y = d[:cut][:, keep], e[:cut][:, keep]
    diff = np.nonzero(~np.all((x == y) | (np.isnan(x) & np.isnan(y)), axis=1))[0]
    same = s2_same and len(diff) == 0
    ok += same
    bad += not same
    first = "" if len(diff) == 0 else f" first diff row {diff[0]} cols " + ",".join(
        c[keep[j]] for j in np.nonzero(x[diff[0]] != y[diff[0]])[0])
    print(f"{seed}: {'same' if same else 'DIFFERENT'} (S2 {'same' if s2_same else 'differs'}, rows compared {cut}, "
          f"{a.run} {r['status']} / {a.ref} {f['status']}){first}")
print(f"[pair] {a.run} vs {a.ref}: {ok}/{ok + bad} identical up to the first recovery")
