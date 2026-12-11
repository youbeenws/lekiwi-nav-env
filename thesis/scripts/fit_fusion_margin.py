#!/usr/bin/env python3
"""Fusion margin (paper §7.5): Fusion uses ExecFeedback for Jd when |block - jd_block| > margin, else asks the VLM.
Rule: the margin is the smallest band edge beyond which ExecFeedback's error rate on calibration Jd checks is not
above the VLM's Jd error rate on the dev images (frozen prompt). Every band closer than that goes to the VLM.

Calibration Jd checks come from GT-arm runs (label = GT, feature = block); duplicate checks (same seed and step, as
paired arms are identical up to the first failure) are counted once.
Usage: fit_fusion_margin.py --runs e1cal_c0_gt e1cal_c0_gt2 --vlm thesis/results/vlm_offline_dev_s2_full_v7.json
Writes fusion_margin (+ provenance) into thesis/configs/exec_thr.json."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EDGES = [0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--thr", default=os.path.join(REPO, "thesis", "configs", "exec_thr.json"))
    a = ap.parse_args()
    cfg = json.load(open(a.thr))
    t = cfg["jd_block"]
    ev = {}
    for name in a.runs:
        for line in open(os.path.join(REPO, "thesis", "results", f"{name}.jsonl")):
            r = json.loads(line)
            for e in r["events"]:
                if e["pt"] == "Jd" and "block" in e:
                    ev[(r["seed"], e["t"])] = (e["gt"] == "dropped", e["block"])
    y = np.array([v[0] for v in ev.values()])
    d = np.array([v[1] - t for v in ev.values()])
    err = (d < 0) != y
    vr = [r for r in json.load(open(a.vlm))["results"] if r["q"] == "jd"]
    vlm_err = float(np.mean([r["ans"] != r["gt"] for r in vr]))
    rows, margin = [], 0.0
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (np.abs(d) >= lo) & (np.abs(d) < hi)
        rate = float(err[m].mean()) if m.sum() else 0.0
        rows.append({"band": [lo, hi], "n": int(m.sum()), "exec_error_rate": round(rate, 4)})
        if m.sum() and rate > vlm_err:
            margin = hi
    share = float((np.abs(d) <= margin).mean())
    left = int((err & (np.abs(d) > margin)).sum())
    print(f"Jd checks {len(d)} (exec errors {int(err.sum())}); VLM Jd error on dev {vlm_err:.3f} (n={len(vr)})")
    for r in rows:
        print(f"  |block-thr| in {r['band']}: n={r['n']} exec error {r['exec_error_rate']:.3f}")
    print(f"fusion_margin = {margin}: {share:.3f} of Jd checks go to the VLM; exec errors left outside {left}")
    cfg["fusion_margin"] = margin
    cfg["fusion_fit"] = {"runs": a.runs, "vlm_dev": os.path.relpath(a.vlm, REPO), "vlm_jd_error": round(vlm_err, 4),
                         "n_checks": int(len(d)), "share_to_vlm": round(share, 4), "exec_errors_outside": left,
                         "bands": rows}
    json.dump(cfg, open(a.thr, "w"), indent=1)


if __name__ == "__main__":
    main()
