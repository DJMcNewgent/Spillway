"""A prompt beyond the native engine's context through `spillway run` (native by default): it is answered by llama.cpp
after an engine swap, and the next short request brings the native engine back.
usage: long_swap_check.py MODEL.gguf [filler lines, default 6000]"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
root = Path(__file__).resolve().parent.parent
PORT = 8104
URL = f"http://127.0.0.1:{PORT}"
env = dict(os.environ, PYTHONIOENCODING="utf-8", SPILLWAY_STORE="0")
log = open(root / "logs" / "long_swap_server.log", "w")
proc = subprocess.Popen([sys.executable, str(root / "spillway.py"), "run", sys.argv[1], "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT, env=env)
def post(content, n=40):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0.0, "top_k": 1, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time(); j = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return (j["choices"][0]["message"].get("content") or "").strip(), time.time() - t, (j.get("usage") or {}).get("prompt_tokens")
def meta():
    return json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=10).read())["data"][0]["meta"]
ok = True
def check(label, good, detail):
    global ok
    ok = ok and bool(good)
    print(f"{'ok   ' if good else 'FAIL '} {label}: {detail}", flush=True)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2); break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("server exited, see logs/long_swap_server.log")
            time.sleep(1)
    m = meta(); check("default backend", m["backend"] == "native", f"{m['backend']}, native context {m.get('ctx')}")
    a, t, n = post("What is the capital of France? One word.")
    check("short request on the native engine", "paris" in a.lower(), f"{a!r} in {t:.2f} s")
    lines = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    filler = [f"Record {i}: the warehouse in sector {i % 97} logged {i * 7 % 1000} crates on day {i % 365}." for i in range(lines)]
    filler[lines // 2] = "Record: the secret code for the audit is 7341."
    a, t, n = post("\n".join(filler) + "\n\nWhat is the secret code for the audit? Answer with the number only.")
    expect_native = len(sys.argv) > 3 and sys.argv[3] == "native"
    check("long prompt (stays native)" if expect_native else "long prompt (engine swap)", "7341" in a and (("llama" in meta()["backend"]) != expect_native), f"{a!r} in {t:.1f} s, {n} prompt tokens; backend now {meta()['backend']}")
    a, t, n = post("What is the capital of Italy? One word.")
    check("short request again (swap back)", "rome" in a.lower() and meta()["backend"] == "native", f"{a!r} in {t:.1f} s; backend now {meta()['backend']}")
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
