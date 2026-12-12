"""S4 BC v4 training demos: episode length and per-phase durations -> the Exp2b step limits (user rule: eval limits
= 2 x the training length).

Phases exactly as rec_s4_runner indexes them at run time (its latches, not the 55D obs cols 53/54, which
skill3_bc_obs recomputes from the end-effector pose every step):
  A = phase_a_flag (obs col 35, = the runner's obs_a latch) set;
  B = until place_open_flag (obs col 52, = the runner's obs_c latch: lowered for 5 steps) first set;
  C = until the runner's obs_d latch, recomputed from the obs with the runner's rule (in C, arm joints within 0.70 of
      REST_POSE and gripper < 0.05 for 3 consecutive steps; rec_s4_runner.py:429-433);
  D = the rest. The demos stop shortly after rest, so D is truncated (Js needs the bottle held, so it can't fire in D).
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
COL_A, COL_C = 35, 52
REST_POSE = np.array([-0.070, -0.207, 0.203, 0.121, 0.024])   # rec_s4_runner.py:116

L, D = [], {"A": [], "B": [], "C": [], "D": []}
with h5py.File(path, "r") as f:
    for k in f:
        o = f[k]["obs"][:]
        T = len(o)
        a = int(np.argmax(o[:, COL_A] < 0.5))
        c = int(np.argmax(o[:, COL_C] > 0.5)) if (o[:, COL_C] > 0.5).any() else T
        ready = (np.linalg.norm(o[:, 0:5] - REST_POSE, axis=1) < 0.70) & (o[:, 5] < 0.05)
        d, run = T, 0
        for t in range(c, T):
            run = run + 1 if ready[t] else 0
            if run >= 3:
                d = t
                break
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
