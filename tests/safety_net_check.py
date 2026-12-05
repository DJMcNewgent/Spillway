"""The safety net around the native engines, through `spillway run` with no flags:
A. the one time check fails (forced by a test switch, in a throwaway cache folder): the model must still be served,
   by llama.cpp, with one plain line saying why;
B. normal case: the check passes (or was passed before) and the native engine serves.
usage: safety_net_check.py MODEL.gguf"""
import json, os, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
root = Path(__file__).resolve().parent.parent
PORT = 8105
URL = f"http://127.0.0.1:{PORT}"
ok = True
def check(label, good, detail):
    global ok
    ok = ok and bool(good)
    print(f"{'ok   ' if good else 'FAIL '} {label}: {detail}", flush=True)
def run(extra_env, logname):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", SPILLWAY_STORE="0", **extra_env)
    logp = root / "logs" / logname
    proc = subprocess.Popen([sys.executable, str(root / "spillway.py"), "run", sys.argv[1], "--port", str(PORT)], stdout=open(logp, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time(); up = False
    try:
        while time.time() - t0 < 900 and proc.poll() is None:
            try:
                urllib.request.urlopen(URL + "/health", timeout=2); up = True; break
            except Exception:
                time.sleep(1)
        ans = ""
        if up:
            body = {"messages": [{"role": "user", "content": "What is the capital of Italy? One word."}], "max_tokens": 24, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            for _ in range(120):                    # llama-server answers 503 while it loads
                try:
                    ans = (json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"].get("content") or "").strip(); break
                except Exception:
                    time.sleep(2)
        return up, ans, time.time() - t0, logp.read_text(encoding="utf-8", errors="replace")
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(3)
with tempfile.TemporaryDirectory() as tmp:
    up, ans, dt, log = run({"SPILLWAY_CACHE": tmp, "SPILLWAY_SELFCHECK_FAIL": "1"}, "safety_net_a.log")
    check("A. failed check: still served", up and "rome" in ans.lower(), f"{ans!r} after {dt:.0f} s")
    check("A. says why in one line", "using llama.cpp for this model" in log, next((ln for ln in log.splitlines() if "using llama.cpp" in ln), "")[:150])
up, ans, dt, log = run({}, "safety_net_b.log")
check("B. normal case served natively", up and "rome" in ans.lower() and "native engine" in log, f"{ans!r} after {dt:.0f} s; " + next((ln for ln in log.splitlines() if "check " in ln or "first use" in ln), "check already passed earlier")[:120])
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
