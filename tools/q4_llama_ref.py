"""llama.cpp reference for the qwen4exp model: greedy continuation with top-5 probabilities per step, using the
placement Spillway plans for the llama.cpp backend (f16 KV cache, no drafts). Writes a JSON next to the log.
usage: q4_llama_ref.py [--prompt TEXT | --ids 1,2,3] [--n 12] [--out logs\q4_llama.json]"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M\Qwen3.8-Flash-Next-FLE-IQ3_M-00001-of-00002.gguf")
SERVER = str(ROOT / "llama.cpp-cuda" / "llama-server.exe")
PORT = 8094


def post(path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="The capital of France is"); ap.add_argument("--ids"); ap.add_argument("--n", type=int, default=12)
ap.add_argument("--out", default=str(ROOT / "logs" / "q4_llama.json"))
a = ap.parse_args()
plan = json.loads(subprocess.run(["py", "-m", "spillway", "plan", MODEL, "--json"], capture_output=True, text=True, cwd=ROOT).stdout)
s = plan["settings"]
cmd = [SERVER, "-m", MODEL, "-c", "8192", "-ngl", str(s["ngl"]), "--device", ",".join(s["devices"]), "-ts", s["ts"], "-sm", s["split_mode"],
       "-t", str(s["threads"]), "-tb", str(s["threads_batch"]), "--port", str(PORT), "-np", "1", "--no-webui"]
for o in s.get("ot", []):
    cmd += ["-ot", o]
print("launch:", " ".join(c if len(c) < 60 else c[:57] + "..." for c in cmd), flush=True)
log = ROOT / "logs" / "q4_llama_server.log"
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
try:
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited:\n" + log.read_text(errors="replace")[-2500:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if time.time() - t0 > 1500:
            raise RuntimeError("llama-server did not come up in 25 minutes")
        time.sleep(2)
    print(f"server up after {time.time() - t0:.0f} s", flush=True)
    ids = [int(x) for x in a.ids.split(",")] if a.ids else post("/tokenize", {"content": a.prompt, "add_special": False, "parse_special": True})["tokens"]
    r = post("/completion", {"prompt": ids, "n_predict": a.n, "temperature": 0, "top_k": 1, "n_probs": 5, "return_tokens": True,
                             "cache_prompt": False, "samplers": ["top_k"]})
    steps = []
    for cp in r.get("completion_probabilities", []):
        tops = cp.get("top_logprobs") or []
        steps.append({"id": cp["id"], "top": [(t["id"], math.exp(t["logprob"]), t.get("token", "")) for t in tops]})
        print(f"step {len(steps) - 1}: " + "  ".join(f"{i}={p:.3f} {s_!r}" for i, p, s_ in steps[-1]["top"]), flush=True)
    print("TEXT:", repr(r.get("content")), "timings:", {k: round(v, 1) for k, v in r.get("timings", {}).items() if k.endswith("per_second")})
    Path(a.out).write_text(json.dumps({"ids": ids, "gen": r.get("tokens"), "steps": steps}))
finally:
    proc.terminate()
    try:
        proc.wait(30)
    except Exception:
        proc.kill()
