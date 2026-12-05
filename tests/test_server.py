"""Smoke test for `spillway run` on the native engine: starts the server, runs chat requests (streamed and not, reasoning on and off,
a follow-up turn that should reuse the cached prefix), prints answers and speeds."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
PORT = 8097
URL = f"http://127.0.0.1:{PORT}"


def post(path, body, stream=False):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.loads(r.read())
    out = {"content": "", "reasoning": "", "chunks": 0, "usage": None}
    for line in r:
        line = line.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        ch = json.loads(line[6:])
        out["chunks"] += 1
        d = ch["choices"][0]["delta"]
        out["content"] += d.get("content") or ""
        out["reasoning"] += d.get("reasoning_content") or ""
        if ch.get("usage"):
            out["usage"] = ch["usage"]
    return out


env = dict(os.environ, PYTHONIOENCODING="utf-8")
log = open(ROOT / "tests" / "server.log", "w")
proc = subprocess.Popen([sys.executable, str(ROOT / "spillway.py"), "run", MODEL, "--port", str(PORT), "--ctx", "16384"],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("server exited: " + (ROOT / "tests" / "server.log").read_text())
            time.sleep(1)
    print("models:", json.loads(urllib.request.urlopen(URL + "/v1/models").read())["data"][0]["id"])

    q1 = [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}]
    r = post("/v1/chat/completions", {"messages": q1, "max_tokens": 2000, "temperature": 0})
    m = r["choices"][0]["message"]
    print(f"\n[thinking on, non-stream] answer={m['content']!r} reasoning_chars={len(m.get('reasoning_content', ''))} "
          f"finish={r['choices'][0]['finish_reason']} timings={r['usage']['timings']}")

    q2 = [{"role": "user", "content": "Write a haiku about GPUs."}]
    s = post("/v1/chat/completions", {"messages": q2, "max_tokens": 200, "stream": True,
                                      "chat_template_kwargs": {"enable_thinking": False}}, stream=True)
    print(f"\n[thinking off, stream] {s['chunks']} chunks, reasoning_chars={len(s['reasoning'])}\n{s['content']}\n"
          f"timings={s['usage']['timings']}")

    q3 = q2 + [{"role": "assistant", "content": s["content"]}, {"role": "user", "content": "Now one about RAM."}]
    s3 = post("/v1/chat/completions", {"messages": q3, "max_tokens": 200, "stream": True,
                                       "chat_template_kwargs": {"enable_thinking": False}}, stream=True)
    print(f"\n[follow-up turn] {s3['content']}\ntimings={s3['usage']['timings']}  (cached_n > 0 means the prefix was reused)")

    c = post("/v1/completions", {"prompt": "The capital of Japan is", "max_tokens": 8, "temperature": 0})
    print(f"\n[completions] {c['choices'][0]['text']!r}")
finally:
    proc.terminate()
    proc.wait(30)
