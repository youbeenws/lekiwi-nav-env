"""Queue job for an offline VLM evaluation (Exp 3): start the local Qwen3-VL server, run thesis/scripts/vlm_offline.py
against it, stop the server. Exists so the VLM (same RTX 3090 as the simulator) only runs as a queue job, never next to
a queue arm (STATUS decision 28). The server is started exactly as rec_runner --vlm_autostart does (same venv, model,
greedy decoding), so offline and closed-loop answers come from the same serving setup.

Usage (queue line; run_queue.sh runs it through run_isaac601.sh, which only runpy's this file):
  <name> thesis/scripts/vlm_offline_queued.py <vlm_offline.py args ...>     (--backend http is added)
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URL = "http://localhost:8000"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
args = list(sys.argv[1:])
if "--experience" in args:  # appended by run_isaac601.sh for Isaac scripts; not a vlm_offline.py option
    i = args.index("--experience")
    del args[i:i + 2]


def alive() -> bool:
    try:
        urllib.request.urlopen(URL + "/health", timeout=2).read()
        return True
    except Exception:
        return False


def pdeath():
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)


env_ = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_"))}
proc = None
if not alive():
    log = os.path.join(REPO, "thesis", "logs", f"local_vlm_offline_{time.strftime('%Y%m%d_%H%M%S')}.log")
    proc = subprocess.Popen([os.path.expanduser("~/.local/share/thesis-vlm-env/bin/python"),
                             os.path.join(REPO, "thesis", "scripts", "local_vlm_server.py"), "--model", MODEL,
                             "--port", "8000"], stdout=open(log, "w"), stderr=subprocess.STDOUT, preexec_fn=pdeath,
                            env=env_)
    t0 = time.time()
    while not alive():
        if proc.poll() is not None or time.time() - t0 > 900:
            sys.exit(f"local VLM server did not come up (see {log})")
        time.sleep(3)
    print(f"[vlmq] local VLM server up in {time.time() - t0:.0f}s (pid {proc.pid}, log {log})", flush=True)
try:
    rc = subprocess.call([sys.executable, os.path.join(REPO, "thesis", "scripts", "vlm_offline.py"), *args,
                          "--backend", "http", "--url", URL, "--model", MODEL], env=env_, cwd=REPO)
finally:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
sys.exit(rc)
