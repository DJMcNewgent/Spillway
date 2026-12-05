"""Same prompts, same model file, both backends: the native engine and the llama.cpp backend (tuned profile).
Starts `spillway serve` (native) or `spillway run --backend llama`, sends four greedy chat requests, stops the server.
usage: py tests\\q4_vs_llama.py native|llama        results: logs\\q4_vs_<backend>.json and stdout"""
import glob
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
backend = sys.argv[1] if len(sys.argv) > 1 else "native"
PORT = 8098 if backend == "native" else 8099
path = sorted(glob.glob((__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M\*.gguf")))[0]
cmd = [sys.executable, "-m", "spillway", "serve" if backend == "native" else "run", path, "--port", str(PORT)]
cmd += ["--backend", "native" if backend == "native" else "llama"]
log = open(ROOT / "logs" / f"q4_vs_{backend}_server.log", "w")
srv = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)

CODE = '''import math


class Rect:
    def __init__(self, w, h):
        self.w = w
        self.h = h

    def area(self):
        return self.w * self.h

    def perimeter(self):
        return 2 * (self.w + self.h)

    def diagonal(self):
        return math.sqrt(self.w ** 2 + self.h ** 2)

    def scale(self, k):
        return Rect(self.w * k, self.h * k)

    def is_square(self):
        return self.w == self.h


def total_area(rects):
    return sum(r.area() for r in rects)


def largest(rects):
    best = None
    for r in rects:
        if best is None or r.area() > best.area():
            best = r
    return best
'''
LONG = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")[:4200]
PROMPTS = [
    ("new text", "Explain step by step how a bill becomes law in the United States.", 300),
    ("copy heavy", "Here is a Python file. Return the whole file with the method `diagonal` renamed to `diag`. Change nothing else.\n\n```python\n" + CODE + "```", 500),
    ("repeated (same as the first)", "Explain step by step how a bill becomes law in the United States.", 300),
    ("long prompt", "Here is part of a README:\n\n" + LONG + "\n\nSummarize it in three bullet points.", 120),
]


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read()), time.perf_counter() - t0


out = []
try:
    t0 = time.time()
    while True:
        if srv.poll() is not None:
            raise SystemExit(f"server exited, see logs\\q4_vs_{backend}_server.log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read()
            break
        except Exception:
            time.sleep(3)
        if time.time() - t0 > 900:
            raise SystemExit("server did not come up in 900 s")
    print(f"{backend}: server up after {time.time() - t0:.0f} s", flush=True)
    for title, prompt, n in PROMPTS:
        r, dt = post({"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0, "enable_thinking": False,
                      "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True})
        tm = r.get("timings") or r.get("usage", {}).get("timings") or {}
        u = r.get("usage", {})
        text = r["choices"][0]["message"].get("content") or ""
        row = {"backend": backend, "case": title, "wall_s": round(dt, 2), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "prompt_tps": round(tm.get("prompt_per_second") or 0, 1), "decode_tps": round(tm.get("predicted_per_second") or 0, 1),
               "prompt_n": tm.get("prompt_n"), "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"), "text": text[:160]}
        out.append(row)
        print(json.dumps(row), flush=True)
finally:
    (ROOT / "logs" / f"q4_vs_{backend}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    subprocess.run(["taskkill", "/PID", str(srv.pid), "/T", "/F"], capture_output=True)   # the llama.cpp backend runs llama-server as a child
    log.close()


