"""Whole request times for llama.cpp with a saved Spillway profile: the three benchmark prompts, greedy, thinking off.
Prints prompt time, decode time and tokens per request (server timings), after one warm up request.
usage: g4_llama_requests.py PROFILE.json"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway import bench  # noqa: E402
from spillway.bench import PROMPTS, render_args  # noqa: E402
from spillway.cli import _caps  # noqa: E402

prof = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
server, caps = _caps(required=True)
port = 8098
argv = [server] + render_args(prof["settings"], prof["model"], caps) + ["--host", "127.0.0.1", "--port", str(port)]
if caps.get("no_webui"):
    argv.append("--no-webui")
env = dict(os.environ); env.update(prof["settings"].get("env") or {})
proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)


def ask(prompt, n):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0, "top_k": 1, "seed": 7, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time(); r = json.loads(urllib.request.urlopen(req, timeout=900).read()); r["_wall"] = time.time() - t
    return r


try:
    for _ in range(600):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            if proc.poll() is not None:
                sys.exit("llama-server did not start")
            time.sleep(1)
    ask("Say hello in five words.", 24)
    print(prof["label"])
    for name, prompt, n in PROMPTS:
        r = ask(prompt, n); t = r.get("timings") or {}
        print(f"{name}: prompt {t.get('prompt_n')} tokens {t.get('prompt_ms', 0) / 1000:.3f} s, decode {t.get('predicted_n')} tokens {t.get('predicted_ms', 0) / 1000:.3f} s "
              f"({t.get('predicted_per_second', 0):.1f} tok/s), request {(t.get('prompt_ms', 0) + t.get('predicted_ms', 0)) / 1000:.3f} s by its timings, {r['_wall']:.3f} s on the wall", flush=True)
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
