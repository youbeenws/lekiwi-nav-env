#!/usr/bin/env python3
"""Summarize thesis result JSONL files: success rate with Wilson 95% CI and status counts.

Usage: python thesis/scripts/summarize.py thesis/results/r4_*.jsonl [--ref r0ref.jsonl]
Handles runner output (field "success") and eval_s3 output (field "status"; success = place_rest).
"""
import collections
import json
import math
import sys


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def row(path):
    R = load(path)
    n = len(R)
    if n and "success" in R[0]:
        k = sum(1 for r in R if r.get("success"))
        status = collections.Counter(r.get("s2_status") or r.get("status") for r in R)
        placed = sum(1 for r in R if r.get("placed_ok"))
    else:  # eval_s3 jsonl
        k = sum(1 for r in R if r["status"] == "place_rest")
        status = collections.Counter(r["status"] for r in R)
        placed = sum(1 for r in R if r["status"] in ("place", "place_open", "place_rest"))
    p, lo, hi = wilson(k, n)
    extra = ""
    if any("placed_ok" in r for r in R) or "status" in (R[0] if R else {}):
        pp, plo, phi = wilson(placed, n)
        extra = f" | placed_ok {placed}/{n} = {pp*100:.1f}% [{plo*100:.1f}, {phi*100:.1f}]"
    att = [r.get("attempts") for r in R if r.get("attempts") is not None]
    att_s = f" | attempts mean {sum(att)/len(att):.2f}" if att else ""
    return f"{path.split('/')[-1]:<44} success {k}/{n} = {p*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]{extra}{att_s}\n    {dict(status)}"


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(row(f))
