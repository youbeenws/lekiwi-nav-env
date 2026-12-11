"""Judges (paper.md §7): common interface, one method per judgment point.

  j1(b)  -> "held" | "fail"            S2 end trigger: grasped and lifted?
  jd(b)  -> "dropped" | "ok"           periodic drop check while lifting
  j3(b)  -> "standing" | "toppled" | "unknown"   object state right after a failure

`b` is the bundle dict the runner builds every step (thesis/src/rec_runner.py: make_bundle).
GT fields (sim state) are only read by GTJudge / NoisyGTJudge; ExecFeedbackJudge reads only signals a
real robot also has: measured / commanded gripper angle, contact force (auxiliary), arm joint state.
"""
from __future__ import annotations

import json

import numpy as np

UP_THR = 0.7          # upright (object up-axis z) below this = toppled (same as classify_failures.py)
JD_OFF_STEPS = 5      # GT drop = eval_s3 good_hold off for this many consecutive steps


class GTJudge:
    name = "gt"

    def j1(self, b):
        return "held" if b["good"] else "fail"

    def jd(self, b):
        return "dropped" if b["good_off_run"] >= JD_OFF_STEPS else "ok"

    def j3(self, b):
        return "standing" if b["upright"] >= UP_THR else "toppled"

    def start_window(self, b, n_checks):
        pass


class NoisyGTJudge(GTJudge):
    """GT answer flipped with probability p (paper §7.2).

    mode sym  : any J1 answer flipped w.p. p, J3 flipped w.p. p, Jd per lift window (below)
    mode fa   : only GT-success answers flipped to failure (false alarms); J3 = GT
    mode miss : only GT-failure answers flipped to success (misses); J3 = GT
    Jd noise is drawn once per lift window (STATUS decision 22): a false alarm fires at one uniformly drawn check
    of the window w.p. p, a real drop is missed for the whole window w.p. p. (A per-check flip would make the
    false-alarm rate grow with the number of checks instead of being p.)
    """

    def __init__(self, p: float, mode: str, seed: int):
        self.p, self.mode = float(p), mode
        self.name = f"noisy_{mode}_{p:g}"
        self.rng = np.random.default_rng([int(seed), 77])
        self.fa_at = None
        self.miss_window = False

    def reseed(self, seed: int):
        self.rng = np.random.default_rng([int(seed), 77])

    def _flip(self):
        return self.rng.random() < self.p

    def j1(self, b):
        gt = super().j1(b)
        if gt == "held" and self.mode in ("sym", "fa") and self._flip():
            return "fail"
        if gt == "fail" and self.mode in ("sym", "miss") and self._flip():
            return "held"
        return gt

    def start_window(self, b, n_checks):
        u_fa, u_miss, u_at = self.rng.random(), self.rng.random(), self.rng.random()
        self.fa_at = (1 + int(u_at * max(1, n_checks))) if (self.mode in ("sym", "fa") and u_fa < self.p) else None
        self.miss_window = self.mode in ("sym", "miss") and u_miss < self.p

    def jd(self, b):
        gt = super().jd(b)
        if gt == "dropped":
            return "ok" if self.miss_window else "dropped"
        return "dropped" if (self.fa_at is not None and b["jd_check"] == self.fa_at) else "ok"

    def j3(self, b):
        gt = super().j3(b)
        if self.mode == "sym" and self._flip():
            return "toppled" if gt == "standing" else "standing"
        return gt


class ExecFeedbackJudge:
    """Execution feedback only (paper §7.3). Thresholds fitted on calibration seeds (thesis/configs/exec_thr.json,
    thesis/scripts/fit_exec_thr.py). Held = the jaw is blocked by the object: the measured gripper angle stays above
    the commanded one by more than `j1_block` (mean over the last W steps) and the gripper is not shut past
    `j1_grip_min`. Optional auxiliary contact gate. J3 is not observable -> "unknown"."""
    name = "exec"

    def __init__(self, thr_path: str):
        self.t = json.load(open(thr_path))

    def _held_now(self, b):
        t = self.t
        ok = (b["block_mean"] > t["j1_block"]) and (b["grip"] > t["j1_grip_min"])
        if t.get("use_contact", False):
            ok = ok and (b["cf_mean"] > t["cf_min"])
        return ok

    def j1(self, b):
        return "held" if self._held_now(b) else "fail"

    def jd(self, b):
        t = self.t
        lost = (b["block_mean"] < t["jd_block"]) or (b["grip"] < t["jd_grip_min"])
        if t.get("use_contact", False):
            lost = lost or (b["cf_mean"] < t["cf_min"])
        return "dropped" if lost else "ok"

    def j3(self, b):
        return "unknown"

    def start_window(self, b, n_checks):
        pass


def make_judge(kind: str, *, p: float = 0.0, mode: str = "sym", seed: int = 0, thr_path: str = "",
               vlm_url: str = "http://localhost:8000", vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct", prompt_dir: str = ""):
    if kind in ("vlm", "fusion"):
        v = VLMJudge(vlm_url, vlm_model, prompt_dir)
        return v if kind == "vlm" else FusionJudge(ExecFeedbackJudge(thr_path), v)
    if kind == "gt":
        return GTJudge()
    if kind == "noisy":
        return NoisyGTJudge(p, mode, seed)
    if kind == "exec":
        return ExecFeedbackJudge(thr_path)
    raise ValueError(kind)


# ── VLM (paper §7.4) and Fusion (§7.5) ──
VLM_WORDS = {"j1": {"HELD": "held", "NOT_HELD": "fail"}, "jd": {"HELD": "ok", "DROPPED": "dropped"},
             "j3": {"STANDING": "standing", "TOPPLED": "toppled"}, "j4": {"PLACED": "placed", "NOT_PLACED": "not_placed"}}


class VLMJudge:
    """OpenAI-compatible chat API (vLLM serving Qwen3-VL-8B-Instruct), temperature 0, synchronous (the simulation
    waits, so results stay reproducible). Fixed-word answers; anything else (incl. UNKNOWN / not visible / parse or
    network failure) -> "unknown". Every call is logged with its latency in self.log."""
    name = "vlm"

    def __init__(self, url: str, model: str, prompt_dir: str, timeout: float = 30.0, keys=("wrist", "base")):
        import json
        import os
        self.url, self.model, self.timeout, self.keys = url.rstrip("/"), model, timeout, keys
        self.prompts = {p: open(os.path.join(prompt_dir, f"{p}.txt")).read().strip() for p in VLM_WORDS}
        self.prompt_dir = prompt_dir
        # optional <prompt_dir>/keys.json: {point: [camera, ...]} (image order); default = all cameras in `keys` order
        kf = os.path.join(prompt_dir, "keys.json")
        kc = json.load(open(kf)) if os.path.exists(kf) else {}
        self.point_keys = {p: list(kc.get(p, keys)) for p in VLM_WORDS}
        self.log = []

    @staticmethod
    def _b64(im):
        import base64
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()

    def ask(self, point: str, images: dict):
        import re
        import time
        import requests
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{self._b64(images[k])}"}}
                   for k in self.point_keys[point] if images.get(k) is not None]
        content.append({"type": "text", "text": self.prompts[point]})
        t0 = time.time()
        raw, ans = "", "unknown"
        try:
            r = requests.post(f"{self.url}/v1/chat/completions", timeout=self.timeout,
                              json={"model": self.model, "temperature": 0.0, "max_tokens": 8,
                                    "messages": [{"role": "user", "content": content}]})
            raw = r.json()["choices"][0]["message"]["content"]
            words = re.findall(r"[A-Z_]+", raw.upper())
            for w in words:
                if w in VLM_WORDS[point]:
                    ans = VLM_WORDS[point][w]
                    break
        except Exception as e:  # network / parse failure -> unknown
            raw = f"ERR {type(e).__name__}: {e}"[:200]
        self.log.append({"point": point, "raw": raw, "ans": ans, "latency": round(time.time() - t0, 3)})
        return ans

    def _imgs(self, b):
        return b["images"]() if callable(b.get("images")) else b.get("images", {})

    def j1(self, b):
        return self.ask("j1", self._imgs(b))      # "unknown" -> the runner does not intervene

    def jd(self, b):
        a = self.ask("jd", self._imgs(b))
        return a if a != "unknown" else "ok"     # unknown during monitoring = no alarm

    def j3(self, b):
        return self.ask("j3", self._imgs(b))

    def j4(self, b):
        return self.ask("j4", self._imgs(b))

    def start_window(self, b, n_checks):
        pass


class FusionJudge:
    """J1 / Jd: ExecFeedback when it is confident (block signal farther than `margin` from its threshold), otherwise
    the VLM; J3 / J4: the VLM (paper §7.5). margin fitted on calibration (thesis/configs/exec_thr.json: fusion_margin)."""
    name = "fusion"

    def __init__(self, exec_judge: ExecFeedbackJudge, vlm: VLMJudge):
        self.ex, self.vlm = exec_judge, vlm
        self.m = float(exec_judge.t.get("fusion_margin", 0.005))
        self.log = vlm.log
        self.n_exec, self.n_vlm = 0, 0

    def j1(self, b):
        if abs(b["block_mean"] - self.ex.t["j1_block"]) > self.m:
            self.n_exec += 1
            return self.ex.j1(b)
        self.n_vlm += 1
        a = self.vlm.j1(b)
        return a if a != "unknown" else self.ex.j1(b)

    def jd(self, b):
        if abs(b["block_mean"] - self.ex.t["jd_block"]) > self.m:
            self.n_exec += 1
            return self.ex.jd(b)
        self.n_vlm += 1
        return self.vlm.jd(b)

    def j3(self, b):
        return self.vlm.j3(b)

    def j4(self, b):
        return self.vlm.j4(b)

    def start_window(self, b, n_checks):
        pass
