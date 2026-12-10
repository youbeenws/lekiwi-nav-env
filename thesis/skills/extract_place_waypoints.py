"""Median joint waypoints of the 18 full teleop place demos (demos/combined_skill3_55d_final.hdf5) for the
scripted place expert: lowering = [t_b, t_rel] (phase_a flag off -> release flag on), retract = release -> rest.
Writes thesis/skills/place_waypoints.json."""
import json
import os
import h5py
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
f = h5py.File(os.path.join(REPO, "demos/combined_skill3_55d_final.hdf5"), "r")
full = [k for k in f if f[k]["obs"][0, 35] > 0.5 and f[k]["obs"][:, 53].max() > 0.5]
low, ret, dest_b, src_b, grip_open, dur = [], [], [], [], [], []
FR = np.linspace(0, 1, 7)
for k in full:
    o = f[k]["obs"][:]
    t_b = int(np.argmax(o[:, 35] < 0.5)); t_rel = int(np.argmax(o[:, 53] > 0.5))
    arm = o[:, 0:5]; grip = o[:, 5]
    rest_d = np.linalg.norm(arm - np.array([-0.070, -0.207, 0.203, 0.121, 0.024]), axis=1)
    after = np.arange(len(o)) > t_rel
    t_rest = int(np.argmax(after & (rest_d < 0.1))) if (after & (rest_d < 0.1)).any() else len(o) - 1
    t_open = t_rel + int(np.argmax(grip[t_rel:] > grip[t_rel] + 0.15)) if (grip[t_rel:] > grip[t_rel] + 0.15).any() else t_rel
    t_ret0 = t_open + int(np.argmax(arm[t_open:, 1] < arm[t_open, 1] - 0.05))
    low.append([arm[int(round(t_b + fr * (t_rel - t_b)))] for fr in FR])
    ret.append([arm[int(round(t_ret0 + fr * (t_rest - t_ret0)))] for fr in FR])
    dest_b.append(o[t_rel, 21:24]); src_b.append(o[t_rel, 36:39]); grip_open.append(grip[t_rel:t_rest].max())
    dur.append([t_rel - t_b, t_ret0 - t_rel, t_rest - t_ret0])
out = {"n_demos": len(full), "frac": FR.tolist(),
       "lower": np.median(np.array(low), 0).round(4).tolist(), "retract": np.median(np.array(ret), 0).round(4).tolist(),
       "dest_b_at_release": np.median(np.array(dest_b), 0).round(4).tolist(),
       "src_b_at_release": np.median(np.array(src_b), 0).round(4).tolist(),
       "grip_open_max_median": float(np.median(grip_open)),
       "durations_median_lower_release_retract": np.median(np.array(dur), 0).tolist()}
json.dump(out, open(os.path.join(REPO, "thesis/skills/place_waypoints.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
