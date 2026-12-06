"""Spillway against stock llama.cpp, model by model, same machine, same requests.

For every model file given (or every .gguf under a folder):
  stock     llama-server -m MODEL            (no other settings: what most guides tell people to run)
  spillway  spillway run MODEL               (no flags; first run measures, later runs use the saved profile)
Both get the same three requests (an explanation, new code, an edit of existing code with a long prompt),
greedy, thinking off where the template has such a switch. Reported: tokens per second over the three
requests, taken from the server's own timings when it gives them, else from the wall clock.

usage: py tools\\compare_stock.py FOLDER_OR_FILES... [--tag NAME] [--only TEXT]
Results: logs\\compare_<tag>.jsonl (a rerun skips finished models), summary logs\\compare_<tag>.md
"""
import json, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path

here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))
from spillway.bench import PROMPTS                      # the same requests the tuner measures with
from spillway.llama import find_binary


def opt(name, default=""):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


vals = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--tag", "--only")}
args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in vals]
tag, only = opt("--tag", "stock"), opt("--only").lower()
skip = re.compile(r"(mmproj|mtp-|dflash-|-0000[2-9]-of-)", re.I)
files = []
for a in args:
    p = Path(a)
    files += sorted(x for x in p.rglob("*.gguf") if not skip.search(x.name)) if p.is_dir() else [p]
files = sorted((f for f in files if only in f.name.lower()), key=lambda f: f.stat().st_size)
res, md = here / "logs" / f"compare_{tag}.jsonl", here / "logs" / f"compare_{tag}.md"
done = {json.loads(l)["file"] for l in res.read_text(encoding="utf-8").splitlines() if l.strip()} if res.exists() else set()
SERVER = find_binary("llama-server")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return [int(x) for x in out.split()]
    except Exception:
        return []


def post(port, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def measure(argv, log, env=None):
    """Start a server, wait until it answers, run the requests, stop it."""
    port = free_port()
    r = {"ok": False}
    before, t0 = vram(), time.time()
    proc = subprocess.Popen(argv + ["--port", str(port)], cwd=str(here), stdout=open(log, "w", encoding="utf-8"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            env=dict(os.environ, PYTHONIOENCODING="utf-8", **(env or {})))
    try:
        up = False
        while time.time() - t0 < 1500 and proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); up = True; break
            except Exception:
                time.sleep(1)
        r["ready_s"] = round(time.time() - t0, 1)
        if not up:
            r["error"] = "exited before it was ready" if proc.poll() is not None else "not ready after 25 minutes"
            return r

        def ask(prompt, n):
            body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0,
                    "top_k": 1, "seed": 7, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
            for _ in range(60):                      # a server can answer 503 while it still loads
                try:
                    t = time.time(); j = post(port, body, 1800); j["_wall"] = time.time() - t; return j
                except Exception as ex:
                    err = str(ex)[:120]; time.sleep(2)
                    if proc.poll() is not None:
                        break
            raise RuntimeError(err)

        ask("Say hello in five words.", 24)                     # warm up: page cache, CUDA graphs
        tok = ms = 0.0
        per = {}
        for name, prompt, n in PROMPTS:
            j = ask(prompt, n)
            t = j.get("timings") or (j.get("usage") or {}).get("timings") or {}
            pn, pms = t.get("predicted_n", 0), t.get("predicted_ms", 0.0)
            if pn and not pms and t.get("predicted_per_second"):      # the native server reports a rate, not a time
                pms = pn / t["predicted_per_second"] * 1000
            if not pn or not pms:
                pn, pms = (j.get("usage") or {}).get("completion_tokens", 0), j["_wall"] * 1000
            tok += pn; ms += pms
            per[name] = round(pn / pms * 1000, 1) if pms else 0.0
        r.update(ok=True, tok_s=round(tok / ms * 1000, 1) if ms else 0.0, per=per, tokens=int(tok),
                 vram_mb=[a - b for a, b in zip(vram(), before)])
        try:
            m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10).read())
            r["backend"] = m["data"][0].get("meta", {}).get("backend") or "llama.cpp"
        except Exception:
            r["backend"] = "llama.cpp"
        return r
    except Exception as ex:
        r["error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
        return r
    finally:
        try:
            tail = [l.strip() for l in Path(log).read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
            r["note"] = next((l for l in tail if l.startswith(("Best:", "Using tuned profile", "backend: native"))), "")[:170]
            if not r["ok"]:
                r["log_tail"] = " | ".join(tail[-3:])[:300]
        except Exception:
            pass
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(6)


print(f"{len(files)} models, {len(done)} already done", flush=True)
for f in files:
    if str(f) in done:
        continue
    row = {"file": str(f), "name": f.name, "gib": round(f.stat().st_size / 2 ** 30, 1)}
    row["stock"] = measure([SERVER, "-m", str(f), "--host", "127.0.0.1"], here / "logs" / f"compare_{tag}_stock.log")
    row["spillway"] = measure([sys.executable, str(here / "spillway.py"), "run", str(f)],
                              here / "logs" / f"compare_{tag}_spillway.log", env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "SPILLWAY_STORE": "0"})
    # SPILLWAY_STORE=0: the native engines remember what they wrote in earlier requests and replay it when the same
    # text comes again. These requests are repeated on every run of this script, so with the store on the native
    # rows would measure recall of an old answer (over 1,000 tok/s) instead of generation.
    with res.open("a", encoding="utf-8") as o:
        o.write(json.dumps(row) + "\n")
    s, w = row["stock"], row["spillway"]
    print(f"{f.name} ({row['gib']} GiB): stock {s.get('tok_s', s.get('error'))} | spillway {w.get('tok_s', w.get('error'))} "
          f"[{w.get('backend', '')}] first start {w.get('ready_s')} s", flush=True)

rows = [json.loads(l) for l in res.read_text(encoding="utf-8").splitlines() if l.strip()] if res.exists() else []
with md.open("w", encoding="utf-8") as o:
    o.write("| Model | Size GiB | Stock llama.cpp tok/s | Spillway tok/s | Ratio | Spillway backend | Spillway chose |\n|---|---|---|---|---|---|---|\n")
    for r in rows:
        s, w = r["stock"], r["spillway"]
        a, b = s.get("tok_s"), w.get("tok_s")
        ratio = f"{b / a:.2f}x" if a and b else ""
        o.write(f"| {r['name']} | {r['gib']} | {a if a else s.get('error')} | {b if b else w.get('error')} | {ratio} | "
                f"{w.get('backend', '')} | {w.get('note', '')} |\n")
(here / "logs" / f"compare_{tag}.done").write_text("ok")
