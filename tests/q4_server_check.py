"""Qwen3.8 Flash Next behind the spillway server: starts `spillway serve`, sends a chat, a streamed chat, a tool call and a
structured output request, then stops the server. Both GPUs and 51 GiB of locked RAM for a minute or two.
usage: py tests\\q4_server_check.py"""
import glob
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8097
path = sorted(glob.glob((__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M\*.gguf")))[0]
log = open(ROOT / "logs" / "q4_server.log", "w")
srv = subprocess.Popen([sys.executable, "-m", "spillway", "serve", path, "--backend", "native", "--port", str(PORT)], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)


def post(body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        if not stream:
            return json.loads(r.read()), time.perf_counter() - t0
        text, n = "", 0
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                ch = d.get("choices") or [{}]
                piece = (ch[0].get("delta") or {}).get("content") or ""
                text += piece; n += bool(piece)
        return {"text": text, "pieces": n}, time.perf_counter() - t0


try:
    t0 = time.time()
    while True:
        if srv.poll() is not None:
            raise SystemExit("server exited, see logs\\q4_server.log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).read()
            break
        except Exception:
            time.sleep(2)
        if time.time() - t0 > 240:
            raise SystemExit("server did not come up in 240 s")
    print(f"server up after {time.time() - t0:.0f} s", flush=True)

    def show(title, r, dt):
        m = r["choices"][0]["message"]
        u = r.get("usage", {}); tm = r.get("timings", {})
        print(f"\n== {title}: {dt:.2f} s, usage {u}, timings {tm}")
        print("content:", (m.get("content") or "")[:300].replace("\n", " | "))
        if m.get("tool_calls"):
            print("tool_calls:", json.dumps(m["tool_calls"])[:300])

    r, dt = post({"messages": [{"role": "user", "content": "Give me three short tips for a first hiking trip."}], "max_tokens": 200, "temperature": 0, "enable_thinking": False})
    show("chat", r, dt)
    r2, dt = post({"messages": [{"role": "user", "content": "Give me three short tips for a first hiking trip."}], "max_tokens": 200, "temperature": 0, "enable_thinking": False})
    show("same chat again (answer is in the draft store now)", r2, dt)
    print("identical:", r["choices"][0]["message"].get("content") == r2["choices"][0]["message"].get("content"))
    s, dt = post({"messages": [{"role": "user", "content": "Count from one to ten in words."}], "max_tokens": 80, "temperature": 0, "stream": True, "enable_thinking": False}, stream=True)
    print(f"\n== streamed: {dt:.2f} s, {s['pieces']} pieces: {s['text'][:200]!r}")
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r, dt = post({"messages": [{"role": "user", "content": "What is the weather in Minneapolis right now?"}], "tools": tools, "max_tokens": 200, "temperature": 0, "enable_thinking": False})
    show("tool call", r, dt)
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "elevation_m": {"type": "integer"}, "country": {"type": "string"}}, "required": ["name", "elevation_m", "country"]}
    r, dt = post({"messages": [{"role": "user", "content": "Give the name, elevation in meters and country of the highest mountain in Europe."}],
                  "response_format": {"type": "json_schema", "json_schema": {"name": "peak", "schema": schema}}, "max_tokens": 120, "temperature": 0})
    show("structured output", r, dt)
    try:
        print("parsed:", json.loads(r["choices"][0]["message"]["content"]))
    except Exception as ex:
        print("JSON did not parse:", ex)
finally:
    srv.terminate()
    try:
        srv.wait(20)
    except Exception:
        srv.kill()
    log.close()

