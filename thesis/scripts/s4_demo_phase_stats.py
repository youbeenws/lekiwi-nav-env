"""S4 BC v4 training demos: episode length and per-phase durations -> the Exp2b step limits (user rule: eval limits
= 2 x the training length).

Phases as rec_s4_runner indexes them (S4 obs 55D): A = phase_a_flag (col 35) set; B = after A until
release_phase_flag (col 53) first set; C = until retract_started_flag (col 54) first set; D = the rest.
Writes thesis/results/s4_demo_phase_stats.json.
Usage: python thesis/scripts/s4_demo_phase_stats.py [demo.hdf5]
"""
import json
import os
import sys

import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "thesis", "data", "demos", "place_expert_v4bc_train.hdf5")
COL_A, COL_REL, COL_RET = 35, 53, 54

L, D = [], {"A": [], "B": [], "C": [], "D": []}
with h5py.File(path, "r") as f:
    for k in f:
        o = f[k]["obs"][:]
        T = len(o)
        a = int(np.argmax(o[:, COL_A] < 0.5))
        c = int(np.argmax(o[:, COL_REL] > 0.5)) if (o[:, COL_REL] > 0.5).any() else T
        d = int(np.argmax(o[:, COL_RET] > 0.5)) if (o[:, COL_RET] > 0.5).any() else T
        L.append(T)
        D["A"].append(a); D["B"].append(c - a); D["C"].append(d - c); D["D"].append(T - d)


def r10(x):
    return int(np.ceil(x / 10.0) * 10)   # the runner checks every 10 steps


out = {"demo": os.path.relpath(path, REPO), "n": len(L),
       "length": {"mean": float(np.mean(L)), "median": float(np.median(L)), "min": int(min(L)), "max": int(max(L))},
       "phase": {p: {"mean": float(np.mean(v)), "median": float(np.median(v)), "max": int(max(v))} for p, v in D.items()}}
out["exp2b"] = {"s4_att_limit": r10(2 * out["length"]["mean"]),
                "t_stall_phase": [r10(2 * out["phase"][p]["mean"]) for p in "ABCD"]}
json.dump(out, open(os.path.join(REPO, "thesis", "results", "s4_demo_phase_stats.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
