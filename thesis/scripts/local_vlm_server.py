"""Minimal local OpenAI-compatible endpoint (POST /v1/chat/completions) backed by transformers, so the closed-loop
VLM judge (thesis/src/judges.py VLMJudge) talks to a local Qwen3-VL exactly like to the vLLM server. Greedy decoding
(= temperature 0). Single-threaded: requests are served one at a time (the simulation waits for each answer anyway).

Usage (separate venv, not the Isaac env):
  nohup ~/.local/share/thesis-vlm-env/bin/python thesis/scripts/local_vlm_server.py --model Qwen/Qwen3-VL-8B-Instruct \
      --port 8000 > thesis/logs/local_vlm_<ts>.log 2>&1 &
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--port", type=int, default=8000)
a = ap.parse_args()
model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
proc = AutoProcessor.from_pretrained(a.model)
print(f"[local_vlm] {a.model} loaded, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)


def generate(messages, max_tokens):
    conv = []
    for m in messages:
        content = []
        for c in m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]:
            if c["type"] == "text":
                content.append({"type": "text", "text": c["text"]})
            elif c["type"] == "image_url":
                b = c["image_url"]["url"].split(",", 1)[1]
                content.append({"type": "image", "image": Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")})
        conv.append({"role": m["role"], "content": content})
    inp = proc.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):          # /health: the socket only listens after the model is loaded
        data = json.dumps({"ok": True, "model": a.model}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        t0 = time.time()
        try:
            text = generate(req["messages"], int(req.get("max_tokens", 16)))
            body = {"choices": [{"message": {"role": "assistant", "content": text}}], "model": a.model}
            code = 200
        except Exception as e:  # report, keep serving
            body, code = {"error": f"{type(e).__name__}: {e}"}, 500
        print(f"[local_vlm] {time.time() - t0:.2f}s {body.get('choices', [{}])[0].get('message', {}).get('content', body)!r}",
              flush=True)
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


HTTPServer(("127.0.0.1", a.port), H).serve_forever()
