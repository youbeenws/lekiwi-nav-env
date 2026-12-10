"""Paired comparison of two runner result files on common seeds (success field), exact McNemar test.
usage: compare_paired.py <a.jsonl> <b.jsonl> [label_a] [label_b]"""
import json
import math
import sys


def load(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        out[r["seed"]] = r
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


a, b = load(sys.argv[1]), load(sys.argv[2])
la = sys.argv[3] if len(sys.argv) > 3 else "A"
lb = sys.argv[4] if len(sys.argv) > 4 else "B"
common = sorted(set(a) & set(b))
n = len(common)
sa = sum(bool(a[s]["success"]) for s in common)
sb = sum(bool(b[s]["success"]) for s in common)
b01 = sum((not a[s]["success"]) and b[s]["success"] for s in common)
b10 = sum(a[s]["success"] and (not b[s]["success"]) for s in common)
m = b01 + b10
p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(0, min(b01, b10) + 1)) / 2 ** m)
print(f"common seeds: {n}")
print(f"{la}: {sa}/{n} = {100*sa/max(n,1):.1f}% [{wilson(sa,n)[0]:.1f}, {wilson(sa,n)[1]:.1f}]")
print(f"{lb}: {sb}/{n} = {100*sb/max(n,1):.1f}% [{wilson(sb,n)[0]:.1f}, {wilson(sb,n)[1]:.1f}]")
print(f"discordant: {lb} only {b01}, {la} only {b10}; exact McNemar p = {p:.3g}")
for key in ("status",):
    from collections import Counter
    print(f"{la} {key}:", dict(Counter(a[s][key] for s in common)))
    print(f"{lb} {key}:", dict(Counter(b[s][key] for s in common)))
