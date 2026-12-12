#!/usr/bin/env python3
"""Tilt experiment (Exp2 add-on): pick C3 test seeds whose S2 success hold ENDED tilted (< 0.8) or upright (>= 0.9).

Source: the Exp1 C3 arms' traces (uprightness at the last step of the 200-step success hold). Per seed the
no-detection arm's value is used, else GT's, else Exec's. Up to --max seeds per group, in seed order.
The experiment re-runs S2 under C3 (delay 3, arm noise 0.02) in rec_s4_runner and hands off to S4 under C0;
its hand-off tilt is re-measured there, so this selection only enriches the tilted group.
Output: thesis/configs/tilt_seeds.json
"""
import argparse
import json
import os

from strict_success import hold_upright, load

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=60)
    a = ap.parse_args()
    end = {}
    for arm in ("none", "gt", "exec"):
        run = f"e1_c3_{arm}"
        R = load(run)
        for s, r in R.items():
            if r["success"] and s not in end:
                end[s] = (float(hold_upright(run, s, r["success_t"])[-1]), arm)
    tilted = sorted(s for s, (u, _) in end.items() if u < 0.8)[:a.max]
    upright = sorted(s for s, (u, _) in end.items() if u >= 0.9)[:a.max]
    out = {"source": "e1_c3_{none,gt,exec} end-of-hold uprightness", "n_success_seeds": len(end),
           "tilted_lt_0.8": tilted, "upright_ge_0.9": upright,
           "available": {"lt_0.8": sum(u < 0.8 for u, _ in end.values()), "ge_0.9": sum(u >= 0.9 for u, _ in end.values())},
           "values": {str(s): [round(u, 4), arm] for s, (u, arm) in sorted(end.items())}}
    json.dump(out, open(os.path.join(REPO, "thesis", "configs", "tilt_seeds.json"), "w"), indent=1)
    print(f"success seeds {len(end)}; tilted (<0.8) available {out['available']['lt_0.8']}, picked {len(tilted)}; "
          f"upright (>=0.9) available {out['available']['ge_0.9']}, picked {len(upright)}")
    print("seed list:", ",".join(str(s) for s in sorted(tilted + upright)))


if __name__ == "__main__":
    main()
