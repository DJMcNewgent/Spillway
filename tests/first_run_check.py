"""First run flow: `spillway run MODEL` with no saved profile must measure, save a profile, and come up serving.
Usage: py -3.13 tests/first_run_check.py MODEL [budget_seconds]   (log: logs/first_run.log, logs/first_run.done)"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent.parent
model, budget = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120
extra = sys.argv[3:]                                   # passed on to `spillway run`, for example --replan
log, done, port = here / "logs" / "first_run.log", here / "logs" / "first_run.done", 8097
done.unlink(missing_ok=True)
t0 = time.time()
with log.open("w", encoding="utf-8") as out:
    proc = subprocess.Popen([sys.executable, "-u", "-m", "spillway", "run", model, "--port", str(port),
                             "--tune-budget", str(budget)] + extra, cwd=here, stdout=out, stderr=subprocess.STDOUT)
    verdict = "TIMEOUT"
    try:
        while time.time() - t0 < budget + 420:
            if proc.poll() is not None:
                verdict = f"EXITED with code {proc.returncode}"
                break
            if "OpenAI-compatible API" in log.read_text(encoding="utf-8", errors="replace"):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if r.status == 200:
                            body = {"messages": [{"role": "user", "content": "Count from 1 to 30."}], "max_tokens": 120,
                                    "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
                            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                                         data=json.dumps(body).encode(),
                                                         headers={"Content-Type": "application/json"})
                            with urllib.request.urlopen(req, timeout=120) as r2:
                                t = json.loads(r2.read()).get("timings", {})
                            verdict = (f"SERVING after {time.time() - t0:.0f} s; reply at "
                                       f"{t.get('predicted_per_second', 0):.1f} tok/s, drafts accepted "
                                       f"{t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}")
                            break
                except OSError:
                    pass
            time.sleep(2)
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
with log.open("a", encoding="utf-8") as out:
    out.write(f"\nRESULT: {verdict}\n")
done.write_text(verdict)
