"""Gemma 4 on the native engine through `spillway run --backend native` and the OpenAI style API: the three benchmark
requests exactly as tools/g4_llama_requests.py sends them to llama.cpp (greedy, thinking off, after a warm up request),
then one streamed request. Prints server timings and wall time per request.
usage: g4_server_check.py MODEL.gguf"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.bench import PROMPTS  # noqa: E402

PORT = 8101
URL = f"http://127.0.0.1:{PORT}"
env = dict(os.environ, PYTHONIOENCODING="utf-8", SPILLWAY_STORE="0")
log = open(root / "logs" / "g4_server_native.log", "w")
proc = subprocess.Popen([sys.executable, str(root / "spillway.py"), "run", sys.argv[1], "--backend", "native", "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT, env=env)


def ask(prompt, n, stream=False):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0, "top_k": 1, "seed": 7, "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time(); r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        j = json.loads(r.read()); j["_wall"] = time.time() - t
        return j
    text, chunks, first = "", 0, None
    for line in r:
        line = line.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        d = json.loads(line[6:])["choices"][0].get("delta", {})
        if d.get("content"):
            first = first or time.time() - t
            text += d["content"]; chunks += 1
    return {"text": text, "chunks": chunks, "first": first, "_wall": time.time() - t}


try:
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2); break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("server exited, see logs/g4_server_native.log")
            time.sleep(1)
    ask("Say hello in five words.", 24)
    tot_t = tot_n = 0
    for name, prompt, n in PROMPTS:
        r = ask(prompt, n); tm = (r.get("usage") or {}).get("timings") or {}
        ct = (r.get("usage") or {}).get("completion_tokens", 0)
        tot_t += r["_wall"]; tot_n += ct
        print(f"{name}: {ct} tokens, {r['_wall']:.3f} s on the wall, finish {r['choices'][0]['finish_reason']}; timings {json.dumps(tm)[:260]}", flush=True)
        print("    ", repr((r["choices"][0]["message"].get("content") or "")[:110]), flush=True)
    print(f"all three: {tot_t:.2f} s on the wall for {tot_n} tokens, {tot_n / tot_t:.1f} tok/s of request time")
    s = ask("Count from one to twelve in words.", 80, stream=True)
    print(f"streamed: {s['chunks']} chunks, first after {s['first']:.3f} s, all after {s['_wall']:.3f} s: {s['text'][:90]!r}")
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    log.close()
