"""llama.cpp (saved Spillway profile) on the long context questions of tests/g4_long_check.py: the same record list and
question at about 8k and 24k tokens, record in the middle. Prints prompt time, decode speed, answer.
usage: g4_llama_long.py PROFILE.json"""
import json, os, random, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.bench import render_args  # noqa: E402
from spillway.cli import _caps  # noqa: E402

prof = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
server, caps = _caps(required=True)
port = 8102
argv = [server] + render_args(prof["settings"], prof["model"], caps) + ["--host", "127.0.0.1", "--port", str(port)]
if caps.get("no_webui"):
    argv.append("--no-webui")
env = dict(os.environ); env.update(prof["settings"].get("env") or {})
proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
rng = random.Random(11)
cities = ["Lisbon", "Osaka", "Tulsa", "Bergen", "Cusco", "Perth", "Dakar", "Quito", "Riga", "Hanoi", "Turin", "Leeds"]
lines = [f"Record {i:05d}: the access code for the {cities[i % len(cities)]} depot is {rng.randrange(100000, 999999)}." for i in range(20000)]


def ask(prompt, n):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0, "top_k": 1, "seed": 1, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


try:
    for _ in range(600):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            if proc.poll() is not None:
                sys.exit("llama-server did not start")
            time.sleep(1)
    ask("Say hello in five words.", 16)
    for n in ([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else (431, 1303)):   # record counts (431: about 10.8k tokens)
        idx = n // 2
        gen = os.environ.get("G4_LONG_GEN") == "1"
        q = "\n".join(lines[:n]) + (f"\n\nWhat is the access code in record {idx:05d}? Answer with the six digit number only." if not gen else
                                    "\n\nList the access codes of records 00100 to 00112, one per line, as: record number, code.")
        r = ask(q, 160 if gen else 24); t = r.get("timings") or {}
        text = r["choices"][0]["message"].get("content") or ""
        if os.environ.get('G4_LONG_SHOW'): print(repr(text), t, flush=True)
        want = lines[idx].rsplit(" ", 1)[1].rstrip(".")
        good = want in text if not gen else all(lines[i].rsplit(" ", 1)[1].rstrip(".") in text for i in range(100, 110))
        print(f"{t.get('prompt_n')} token prompt: {'right' if good else 'WRONG'} ({text.strip()[:30]!r}); prompt {t.get('prompt_ms', 0) / 1000:.2f} s "
              f"({t.get('prompt_per_second', 0):.0f} tok/s), decode {t.get('predicted_n')} tokens at {t.get('predicted_per_second', 0):.0f} tok/s", flush=True)
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
