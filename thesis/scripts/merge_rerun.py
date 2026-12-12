#!/usr/bin/env python3
"""Replace episodes of a run with a clean single-seed rerun (same command, same code; episodes are deterministic per
seed, §0 reproducibility). Used for e1_c0_vlm seed 300033, whose physics failed (PhysX GPU kernel launch errors
13:19:20-13:20:16 on 12/12 while another GPU job ran; its trace differs from the no-detection arm from step 0, every
other episode matches bit for bit up to the first decision).

  merge_rerun.py --target e1_c0_vlm --source e1_c0_vlm_s300033 --seeds 300033 --reason "..."

Replaces the target's JSONL row, trace and images for those seeds; the replaced rows are kept in
thesis/results/<target>.replaced.jsonl with the reason.
"""
import argparse
import glob
import json
import os
import shutil

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "thesis", "results")
TR = os.path.join(REPO, "thesis", "data", "traces")
IMG = os.path.join(REPO, "thesis", "data", "images")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--reason", required=True)
    a = ap.parse_args()
    seeds = {int(x) for x in a.seeds.split(",")}
    src = {r["seed"]: r for r in map(json.loads, open(os.path.join(RES, f"{a.source}.jsonl")))}
    assert seeds <= set(src), f"source lacks {seeds - set(src)}"
    tp = os.path.join(RES, f"{a.target}.jsonl")
    rows = [json.loads(l) for l in open(tp) if l.strip()]
    with open(os.path.join(RES, f"{a.target}.replaced.jsonl"), "a") as fh:
        for r in rows:
            if r["seed"] in seeds:
                fh.write(json.dumps({"reason": a.reason, "replaced_by": a.source, "row": r}) + "\n")
    out = [src[r["seed"]] if r["seed"] in seeds else r for r in rows]
    with open(tp + ".tmp", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    os.replace(tp + ".tmp", tp)
    for s in seeds:
        shutil.copy2(os.path.join(TR, a.source, f"{s}.npz"), os.path.join(TR, a.target, f"{s}.npz"))
        for f in glob.glob(os.path.join(IMG, a.target, f"{s}_*")):
            os.remove(f)
        for f in glob.glob(os.path.join(IMG, a.source, f"{s}_*")):
            shutil.copy2(f, os.path.join(IMG, a.target, os.path.basename(f)))
        print(f"seed {s}: {next(r['status'] for r in rows if r['seed'] == s)} -> {src[s]['status']} "
              f"(t={src[s]['steps']})")


if __name__ == "__main__":
    main()
