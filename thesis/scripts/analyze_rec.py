"""Summarize rec_runner results (paper §10 Phase 6 metrics).

Usage: python thesis/scripts/analyze_rec.py <base_none.jsonl> <arm1.jsonl> [<arm2.jsonl> ...] [--md]
For every arm: success (Wilson 95%), status counts, steps, recoveries by kind/type and their success, toppled during
recovery, time saved on terminated episodes, per-point judge confusion (J1/Jd/J3) with per-class recall and balanced
accuracy, and the paired comparison against the first file (rescued = base fail & arm success, broken = base
success & arm fail, exact McNemar p). False alarms that cut a would-be success are counted separately.
"""
from __future__ import annotations

import collections
import json
import math
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * s)


def load(p):
    return {r["seed"]: r for r in (json.loads(l) for l in open(p))}


def hold15(name, r):
    """Auxiliary metric (training's SR definition): eval_s3 good_hold for >= 15 consecutive steps within the budget.
    From the record when logged, else from the trace's `good` column; None if neither exists."""
    if "hold15" in r:
        return bool(r["hold15"])
    try:
        import os
        import numpy as np
        d = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                 "thesis", "data", "traces", os.path.basename(name)[:-6], f"{r['seed']}.npz"))
        g = d["data"][:, list(d["cols"]).index("good")] > 0.5
        run = best = 0
        for x in g:
            run = run + 1 if x else 0
            best = max(best, run)
        return best >= 15
    except Exception:
        return None


def summarize(name, R, base=None):
    n = len(R)
    k = sum(r["success"] for r in R.values())
    lo, hi = wilson(k, n)
    st = collections.Counter(r["status"] for r in R.values())
    out = [f"## {name}", f"success {k}/{n} = {100 * k / max(1, n):.1f}% [{lo:.1f}, {hi:.1f}]   status {dict(st)}"]
    h = [hold15(name, r) for r in R.values()]
    if all(x is not None for x in h) and h:
        k15 = sum(h)
        lo15, hi15 = wilson(k15, n)
        out.append(f"aux: held >= 15 steps {k15}/{n} = {100 * k15 / n:.1f}% [{lo15:.1f}, {hi15:.1f}]")
    stp = [r["steps"] for r in R.values()]
    succ_t = sorted(r["success_t"] for r in R.values() if r["success"])
    out.append(f"steps mean {sum(stp) / max(1, n):.0f}; success time median {succ_t[len(succ_t) // 2] if succ_t else '-'}")
    recs = [x for r in R.values() for x in r["recs"]]
    if recs:
        by = collections.Counter((x["kind"], x["ftype"]) for x in recs)
        out.append(f"recoveries {len(recs)} {dict(by)}; toppled during recovery "
                   f"{sum(1 for x in recs if x.get('toppled_during'))}; mean steps "
                   f"{sum(x.get('steps', 0) for x in recs) / len(recs):.0f}")
        # recovery success: episodes with >=1 recovery that ended in success
        er = [r for r in R.values() if r["n_rec"] > 0]
        out.append(f"episodes with recovery {len(er)}, of which success {sum(r['success'] for r in er)}")
    term = [r for r in R.values() if r["status"] in ("terminated_toppled", "exhausted", "toppled_during_recovery")]
    if term:
        out.append(f"terminated early {len(term)}: steps saved mean {sum(r['saved'] for r in term) / len(term):.0f}")
    # judge confusion
    for pt, pos in (("J1", "fail"), ("Jd", "dropped"), ("J3", "toppled")):
        ev = [e for r in R.values() for e in r["events"] if e["pt"] == pt]
        if not ev:
            continue
        cm = collections.Counter((e["gt"], e["dec"]) for e in ev)
        classes = sorted({e["gt"] for e in ev})
        rec = {c: cm[(c, c)] / max(1, sum(v for (g, _), v in cm.items() if g == c)) for c in classes}
        ba = sum(rec.values()) / max(1, len(rec))
        out.append(f"{pt}: n={len(ev)} confusion {dict(cm)} recall {{{', '.join(f'{c}: {v:.3f}' for c, v in rec.items())}}} "
                   f"bal.acc {ba:.3f}")
    ostate = collections.Counter((e["ftype"], e["ostate"]) for r in R.values() for e in r["events"] if e["pt"] == "J3")
    if ostate:
        fl = sum(ostate.values())
        recv = sum(v for (f, o), v in ostate.items() if o in ("holding", "standing"))
        out.append(f"failure type x object state at the failure judgment {dict(ostate)}; recoverable {recv}/{fl}")
    if base is not None:
        common = sorted(set(R) & set(base))
        b = sum(1 for s in common if not base[s]["success"] and R[s]["success"])
        c = sum(1 for s in common if base[s]["success"] and not R[s]["success"])
        fa_cut = sum(1 for s in common if base[s]["success"] and not R[s]["success"]
                     and any(e["pt"] in ("J1", "Jd") and e["gt"] in ("held", "ok") and e["dec"] in ("fail", "dropped")
                             for e in R[s]["events"]))
        kb = sum(base[s]["success"] for s in common)
        ka = sum(R[s]["success"] for s in common)
        out.append(f"paired vs base on {len(common)}: base {kb} -> arm {ka}; rescued {b}, broken {c} "
                   f"(by a false alarm {fa_cut}); exact McNemar p={mcnemar_exact(b, c):.3g}")
    return "\n".join(out)


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    base = load(files[0])
    print(summarize(files[0], base))
    for f in files[1:]:
        print()
        print(summarize(f, load(f), base))


if __name__ == "__main__":
    main()
