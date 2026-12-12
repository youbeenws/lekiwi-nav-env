#!/usr/bin/env python3
"""Experiment-code hash per run, so "all arms ran the same code" is one table row.

Each run's config records the repository HEAD at start (`git`). HEAD moves with every results/docs commit, so it
can't show that code was unchanged. This script hashes only the files the runners execute, at that recorded commit:
git object ids of CODE_PATHS (thesis/src tree, env / policy modules, judge thresholds, Exp1b parameters, prompts),
combined into one short hash. Checkpoints are not in git: their sha256 is taken from disk, and every checkpoint
file's mtime is checked to be older than the earliest run listed (so the file on disk is the file each run loaded).
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "thesis", "results")
CODE_PATHS = ["thesis/src", "lekiwi_skill2_eval.py", "lekiwi_skill2_env.py", "lekiwi_robot_cfg.py",
              "diffusion_policy.py", "skill3_bc_obs.py", "thesis/configs/exec_thr.json",
              "thesis/configs/exp1b_params.json", "thesis/configs/j1_trigger.json", "thesis/prompts"]
CKPT_KEYS = ("s2_bc", "s2_resip", "s4_bc", "s4_resip", "s3_bc", "s3_resip", "carry_bc", "place_bc")


def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()


def code_hash(commit):
    ids = []
    for p in CODE_PATHS:
        oid = git("rev-parse", f"{commit}:{p}")
        ids.append(f"{p}={oid or 'absent'}")
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()[:10]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="e1_,e1b_,e2a_,e2b_", help="run-name prefixes to include")
    ap.add_argument("--json", default=os.path.join(RES, "code_hash.json"))
    a = ap.parse_args()
    pre = tuple(a.prefix.split(","))
    runs = {}
    for c in sorted(glob.glob(os.path.join(RES, "*.config.json"))):
        name = os.path.basename(c)[:-len(".config.json")]
        if not name.startswith(pre):
            continue
        d = json.load(open(c))
        if "git" not in d:
            continue
        ck = {k: d[k] for k in CKPT_KEYS if isinstance(d.get(k), str) and d[k]}
        runs[name] = {"commit": d["git"], "code": code_hash(d["git"]), "started": d.get("started", ""), "ckpt": ck}
    # checkpoints: hash from disk, mtime older than the earliest run
    first = min((r["started"] for r in runs.values() if r["started"]), default="")
    ck_files = sorted({p for r in runs.values() for p in r["ckpt"].values()})
    ck_info = {}
    for p in ck_files:
        fp = p if os.path.isabs(p) else os.path.join(REPO, p)
        if os.path.exists(fp):
            mt = subprocess.run(["date", "-r", fp, "+%Y-%m-%d %H:%M:%S"], capture_output=True, text=True).stdout.strip()
            ck_info[p] = {"sha256": sha256(fp), "mtime": mt, "older_than_first_run": mt < first}
        else:
            ck_info[p] = {"missing": True}
    groups = defaultdict(list)
    for n, r in runs.items():
        groups[(r["code"], json.dumps(r["ckpt"], sort_keys=True))].append(n)
    print("| code hash | checkpoints | runs |")
    print("|---|---|---|")
    for (h, ck), names in sorted(groups.items(), key=lambda kv: min(runs[n]["started"] for n in kv[1])):
        cks = ", ".join(f"{os.path.basename(v)} {ck_info.get(v, {}).get('sha256', '?')}" for v in json.loads(ck).values())
        print(f"| `{h}` | {cks} | {len(names)}: {', '.join(sorted(names))} |")
    print("\ncheckpoint files:", json.dumps(ck_info, indent=1))
    json.dump({"code_paths": CODE_PATHS, "runs": runs, "checkpoints": ck_info}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
