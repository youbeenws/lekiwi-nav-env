#!/usr/bin/env python3
"""Repeat variance (작성계획서 "반복 편차"): how much the success rate moves when the same task is run again on
different seeds. The 200 test seeds of each Exp1 arm are split into 4 blocks of 50 consecutive seeds (300000-049,
050-099, 100-149, 150-199); per condition x arm we report the block success rates, their sample SD (ddof=1) and range.
Blocks are the same seeds in every arm, so arms are compared block by block. For reference, a binomial with p = 0.4
and n = 50 has SD 6.9 pp from sampling alone.
"Same seed, separate runs -> identical result" is reproducibility, not repeat variance (RESULTS §0).
"""
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "thesis", "results")
BLOCKS = [(300000 + 50 * i, 300000 + 50 * (i + 1)) for i in range(4)]


def load(name):
    p = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(p):
        return None
    R = {r["seed"]: r for r in map(json.loads, (l for l in open(p) if l.strip()))}
    try:
        n = int(json.load(open(p[:-len(".jsonl")] + ".config.json"))["n"])
    except (OSError, KeyError, ValueError):
        return None
    return R if len(R) >= n else None          # complete arms only


def main():
    out, md = {}, ["| cond | arm | block success (%) | mean | SD (pp) | range (pp) |", "|---|---|---|---|---|---|"]
    for c in ("c0", "c1", "c2", "c3"):
        for arm in ("none", "gt", "exec", "vlm", "fusion"):
            R = load(f"e1_{c}_{arm}")
            if R is None:
                continue
            br = []
            for lo, hi in BLOCKS:
                S = [R[s]["success"] for s in range(lo, hi) if s in R]
                br.append(100.0 * sum(S) / len(S))
            br = np.array(br)
            sd, rg = float(br.std(ddof=1)), float(br.max() - br.min())
            out[f"{c}_{arm}"] = {"blocks": br.tolist(), "mean": float(br.mean()), "sd": sd, "range": rg}
            md.append(f"| {c.upper()} | {arm} | {' / '.join(f'{x:.0f}' for x in br)} | {br.mean():.1f} | {sd:.1f} | {rg:.0f} |")
    txt = "\n".join(md)
    print(txt)
    json.dump(out, open(os.path.join(RES, "exp1_repeat_variance.json"), "w"), indent=1)
    open(os.path.join(RES, "exp1_repeat_variance.md"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
