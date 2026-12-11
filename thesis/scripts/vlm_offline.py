"""Exp 3 offline VLM judge accuracy on saved judgment-event images (paper §7.4, Phase 4/5).

Usage:
  # local small model (image-path / prompt debugging, paper §7: Qwen3-VL-2B/4B via transformers)
  ~/.local/share/thesis-vlm-env/bin/python thesis/scripts/vlm_offline.py thesis/data/images/<run> [...] \
      --backend local --model Qwen/Qwen3-VL-2B-Instruct --tag local2b
  # server (OpenAI-compatible vLLM, Qwen3-VL-8B-Instruct through the SSH tunnel)
  python thesis/scripts/vlm_offline.py thesis/data/images/<run> [...] --backend http --tag v1_8b
Options: --prompt_dir thesis/prompts/v1, --split dev|test|all (seed ranges 200000+/300000+), --limit N per point.
Writes thesis/results/vlm_offline_<tag>.json (every answer) and prints per point: confusion, per-class recall,
balanced accuracy, unknown rate, latency.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "thesis", "src"))

PT2Q = {"J1": "j1", "Jd": "jd", "J3": "j3", "J3s4": "j3", "J4": "j4"}
WORDS = {"j1": {"HELD": "held", "NOT_HELD": "fail"}, "jd": {"HELD": "ok", "DROPPED": "dropped"},
         "j3": {"STANDING": "standing", "TOPPLED": "toppled"}, "j4": {"PLACED": "placed", "NOT_PLACED": "not_placed"}}
SPLITS = {"calibration": (100000, 200000), "dev": (200000, 300000), "test": (300000, 400000), "all": (0, 10 ** 9)}


def parse(q, raw):
    for w in re.findall(r"[A-Z_]+", raw.upper()):
        if w in WORDS[q]:
            return WORDS[q][w]
    return "unknown"


class Local:
    def __init__(self, model):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.m = Qwen3VLForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
        self.p = AutoProcessor.from_pretrained(model)

    def __call__(self, prompt, images):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in images]
                 + [{"type": "text", "text": prompt}]}]
        inp = self.p.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                         return_tensors="pt").to(self.m.device)
        with self.torch.no_grad():
            out = self.m.generate(**inp, max_new_tokens=8, do_sample=False)
        return self.p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class Http:
    def __init__(self, url, model):
        from judges import VLMJudge
        self.j = VLMJudge(url, model, os.path.join(REPO, "thesis", "prompts", "v1"))
        self.url, self.model = url, model

    def __call__(self, prompt, images):
        import base64
        import io
        import requests
        content = []
        for im in images:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                                      + base64.b64encode(buf.getvalue()).decode()}})
        content.append({"type": "text", "text": prompt})
        r = requests.post(f"{self.url}/v1/chat/completions", timeout=60,
                          json={"model": self.model, "temperature": 0.0, "max_tokens": 8,
                                "messages": [{"role": "user", "content": content}]})
        return r.json()["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--backend", choices=["local", "http"], default="local")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--prompt_dir", default=os.path.join(REPO, "thesis", "prompts", "v1"))
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keys", default="", help="override cameras for every point; default = <prompt_dir>/keys.json, "
                                                "else wrist,base")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    from PIL import Image
    prompts = {q: open(os.path.join(a.prompt_dir, f"{q}.txt")).read().strip() for q in WORDS}
    lo, hi = SPLITS[a.split]
    events = []
    for d in a.dirs:
        for line in open(os.path.join(d, "meta.jsonl")):
            e = json.loads(line)
            if e.get("pt") in PT2Q and lo <= int(e["seed"]) < hi and e.get("files"):
                e["_dir"] = d
                events.append(e)
    if a.limit:
        per = collections.defaultdict(list)
        for e in events:
            per[e["pt"]].append(e)
        events = [e for v in per.values() for e in v[:a.limit]]
    backend = Local(a.model) if a.backend == "local" else Http(a.url, a.model)
    kf = os.path.join(a.prompt_dir, "keys.json")
    kc = json.load(open(kf)) if os.path.exists(kf) else {}
    pkeys = {q: (a.keys.split(",") if a.keys else list(kc.get(q, ["wrist", "base"]))) for q in WORDS}
    keys = pkeys
    res = []
    for i, e in enumerate(events):
        q = PT2Q[e["pt"]]
        ims = [Image.open(os.path.join(e["_dir"], e["files"][k])).convert("RGB") for k in keys[q] if k in e["files"]]
        t0 = time.time()
        try:
            raw = backend(prompts[q], ims)
        except Exception as ex:
            raw = f"ERR {type(ex).__name__}"
        res.append({"seed": e["seed"], "run": e.get("run"), "pt": e["pt"], "q": q, "gt": e["gt"], "raw": raw,
                    "ans": parse(q, raw), "latency": round(time.time() - t0, 3), "ftype": e.get("ftype"),
                    "files": e["files"]})
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(events)}")
    out = os.path.join(REPO, "thesis", "results", f"vlm_offline_{a.tag}.json")
    json.dump({"backend": a.backend, "model": a.model, "prompt_dir": a.prompt_dir, "split": a.split, "keys": keys,
               "results": res}, open(out, "w"), indent=1)
    for q in WORDS:
        R = [r for r in res if r["q"] == q]
        if not R:
            continue
        cm = collections.Counter((r["gt"], r["ans"]) for r in R)
        cls = sorted({r["gt"] for r in R})
        rec = {c: cm[(c, c)] / max(1, sum(v for (g, _), v in cm.items() if g == c)) for c in cls}
        unk = sum(1 for r in R if r["ans"] == "unknown") / len(R)
        lat = sorted(r["latency"] for r in R)
        print(f"[{q}] n={len(R)} confusion {dict(cm)} recall {({k: round(v, 3) for k, v in rec.items()})} "
              f"bal.acc {sum(rec.values()) / len(rec):.3f} unknown {unk:.2f} latency p50 {lat[len(lat) // 2]:.2f}s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
