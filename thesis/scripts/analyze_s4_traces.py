"""S4 failure-mechanism analysis from runner traces (s2s4 mode, --trace).

Usage: python thesis/scripts/analyze_s4_traces.py <run_name> [--out_dir thesis/data/diag]
For every episode: hand-off state, S4 outcome, and for drops the 40 steps before the drop:
  slip   = EE-object distance grows >= 1.5 cm while contact force falls (object slides out of the jaws)
  tilt   = upright falls >= 0.15 before the hold is lost
  jerk   = |base accel| or |arm joint speed| spikes in the window (top decile of carry phases)
  cup    = object within 0.12 m (xy) of the cup when the hold is lost
For timeouts: the last phase reached and how far the base / arm got.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CF_THR = 0.55
DT = 0.04  # env step (sim dt 0.02 x decimation 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out_dir", default=os.path.join(REPO, "thesis", "data", "diag"))
    a = ap.parse_args()
    recs = {r["seed"]: r for r in map(json.loads, open(os.path.join(a.out_dir, f"{a.run}.jsonl")))}
    rows, mech = [], collections.Counter()
    for f in sorted(glob.glob(os.path.join(REPO, "thesis", "data", "traces", a.run, "*.npz"))):
        z = np.load(f)
        d, cols = z["data"], list(z["cols"])
        c = {n: d[:, i] for i, n in enumerate(cols)}
        seed = int(os.path.basename(f)[:-4])
        r = recs.get(seed)
        if r is None or r.get("mode") != "s2s4":
            continue
        m4 = c["phase"] == 3
        if not m4.any():
            continue
        i4 = np.flatnonzero(m4)
        h0 = i4[0]
        info = {"seed": seed, "status": r["status"], "s4_steps": int(m4.sum()),
                "hand_grip": round(float(c["grip"][h0]), 3), "hand_grip_tgt": round(float(c["grip_tgt"][h0]), 3),
                "hand_cf": round(float(c["cf"][h0]), 2), "hand_ee_obj": round(float(c["ee_obj"][h0]), 3),
                "hand_objz": round(float(c["objz"][h0]), 3)}
        d4 = {n: v[m4] for n, v in c.items()}
        vb = np.stack([d4["base_vx"], d4["base_vy"]], 1)
        acc = np.r_[0.0, np.linalg.norm(np.diff(vb, axis=0), axis=1) / DT]
        arm = np.stack([d4[f"arm{j}"] for j in range(5)], 1)
        aspd = np.r_[0.0, np.abs(np.diff(arm, axis=0)).max(1) / DT]
        info["acc_p90"] = round(float(np.percentile(acc, 90)), 3)
        info["armspd_p90"] = round(float(np.percentile(aspd, 90)), 3)
        info["min_cup_dxy"] = round(float(d4["cup_dxy"].min()), 3)
        info["reached_B"] = bool((d4["s4_obs_a"] < 0.5).any())
        info["reached_C"] = bool((d4["s4_obs_c"] > 0.5).any())
        if r["status"] == "drop":
            hold = (d4["cf"] > CF_THR) & (d4["grip"] < 0.65)
            lost = len(hold) - 1
            for t in range(len(hold) - 1, -1, -1):
                if hold[t]:
                    lost = t + 1
                    break
            lost = min(lost, len(hold) - 1)
            w0 = max(0, lost - 40)
            w = slice(w0, lost + 1)
            dee = float(d4["ee_obj"][w][-1] - d4["ee_obj"][w][0])
            dup = float(d4["upright"][w][0] - d4["upright"][w].min())
            info.update(lost_step=int(lost), phase_at_loss=("A" if d4["s4_obs_a"][lost] > 0.5 else "B"),
                        d_ee_obj=round(dee, 3), d_upright=round(dup, 3),
                        cf_start=round(float(d4["cf"][w][0]), 2), cf_min=round(float(d4["cf"][w].min()), 2),
                        win_acc_max=round(float(acc[w].max()), 3), win_armspd_max=round(float(aspd[w].max()), 3),
                        cup_dxy_at_loss=round(float(d4["cup_dxy"][lost]), 3), objz_at_loss=round(float(d4["objz"][lost]), 3),
                        grip_at_loss=round(float(d4["grip"][lost]), 3), grip_tgt_at_loss=round(float(d4["grip_tgt"][lost]), 3))
            tags = []
            if dee >= 0.015:
                tags.append("slip")
            if dup >= 0.15:
                tags.append("tilt")
            if info["cup_dxy_at_loss"] < 0.12:
                tags.append("cup")
            if acc[w].max() > max(1.0, 2 * info["acc_p90"]) or aspd[w].max() > max(2.0, 2 * info["armspd_p90"]):
                tags.append("jerk")
            info["mech"] = "+".join(tags) or "other"
            mech[info["mech"]] += 1
        rows.append(info)
    print(f"episodes with S4: {len(rows)}  status: {dict(collections.Counter(x['status'] for x in rows))}")
    print(f"drop mechanisms: {dict(mech)}")
    keys = ["seed", "status", "s4_steps", "hand_grip", "hand_grip_tgt", "hand_cf", "hand_ee_obj", "reached_B", "reached_C",
            "min_cup_dxy", "lost_step", "phase_at_loss", "d_ee_obj", "d_upright", "cf_start", "cf_min", "win_acc_max",
            "win_armspd_max", "cup_dxy_at_loss", "grip_at_loss", "grip_tgt_at_loss", "mech"]
    for x in rows:
        print({k: x[k] for k in keys if k in x})
    with open(os.path.join(a.out_dir, f"{a.run}_s4mech.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
