"""Zero touch audit: what a user gets from `spillway run MODEL` with no flags and no preparation, for every chat model
on this PC. For each file: does it come up, how long until it answers, which backend Spillway chose, is a simple
answer right, how fast does it write. Results are appended to logs/audit_all.jsonl (a rerun skips files already done;
delete the file to start over) and summarised in logs/audit_all.log.
usage: py -3.13 tools\audit_all.py [models_root] [--max-gib N] [--only TEXT]"""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

def _opt(name, default=""):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

_vals = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--max-gib", "--only", "--tag")}
args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in _vals]
root = Path(args[0] if args else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS")))
max_gib = float(_opt("--max-gib", "1e9"))
only = _opt("--only").lower()
tag = _opt("--tag", "all")            # separate result files per audit, e.g. --tag 8gb with SPILLWAY_SIM_VRAM_MB=8192
here = Path(__file__).resolve().parent.parent
res_file, log, done = here / "logs" / f"audit_{tag}.jsonl", here / "logs" / f"audit_{tag}.log", here / "logs" / f"audit_{tag}.done"


def _gib(f: Path) -> float:
    """Size of the model, all parts of a split file included."""
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", f.name)
    parts = list(f.parent.glob(m.group(1) + "-*-of-" + m.group(2) + ".gguf")) if m else [f]
    return round(sum(p.stat().st_size for p in parts) / 2 ** 30, 1)


def _vram() -> list:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return [int(x) for x in out.split()]
    except Exception:
        return []
done.unlink(missing_ok=True)
skip = re.compile(r"(mmproj|mtp-|dflash-|LiLiCorr|vision|whisper|tts|embed|orpheus|Wan2|rerank|-0000[2-9]-of-)", re.I)
files = sorted((p for p in root.rglob("*.gguf") if not skip.search(p.name) and "snapshots" not in p.parts), key=lambda p: p.stat().st_size)
seen = set()
if res_file.exists():
    seen = {json.loads(ln)["file"] for ln in res_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
import socket
_s = socket.socket(); _s.bind(("127.0.0.1", 0)); PORT = _s.getsockname()[1]; _s.close()      # a port nothing else on this PC uses
URL = f"http://127.0.0.1:{PORT}"

def post(body, timeout):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def one(f: Path) -> dict:
    r = {"file": str(f), "name": f.name, "gib": _gib(f), "ok": False, "vram_before_mb": _vram()}
    slog = here / "logs" / f"audit_{tag}_server.log"
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, str(here / "spillway.py"), "run", str(f), "--port", str(PORT)], cwd=str(here), stdout=open(slog, "w", encoding="utf-8"), stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    try:
        up = False
        while time.time() - t0 < 1200 and proc.poll() is None:
            try:
                urllib.request.urlopen(URL + "/health", timeout=2); up = True; break
            except Exception:
                time.sleep(1)
        r["ready_s"] = round(time.time() - t0, 1)
        if not up:
            r["error"] = "server exited before it was ready" if proc.poll() is not None else "not ready after 20 minutes"
            return r
        q = {"messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}], "max_tokens": 200, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
        j = None
        for _ in range(180):                         # a llama.cpp server can answer 503 while it still loads
            try:
                j = post(q, 900); break
            except Exception as ex:
                r["error"] = str(ex)[:160]; time.sleep(2)
                if proc.poll() is not None:
                    break
        if j is None:
            return r
        r.pop("error", None)
        msg = j["choices"][0]["message"]; r["first_answer_s"] = round(time.time() - t0, 1)
        r["answer"] = ((msg.get("content") or "") + (" [reasoning only]" if not msg.get("content") and msg.get("reasoning_content") else "")).strip()[:60]
        r["right"] = "paris" in ((msg.get("content") or "") + (msg.get("reasoning_content") or "")).lower()
        try:
            r["backend"] = json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=10).read())["data"][0].get("meta", {}).get("backend") or "llama.cpp"
        except Exception:
            r["backend"] = "llama.cpp"
        j = post({"messages": [{"role": "user", "content": "Explain in about 150 words how a heat pump can heat a house in winter."}], "max_tokens": 220, "temperature": 0.0,
                  "chat_template_kwargs": {"enable_thinking": False}}, 1800)
        tm = j.get("timings") or (j.get("usage") or {}).get("timings") or {}
        r["tok_s"] = round(float(tm.get("predicted_per_second") or 0), 1); r["tokens"] = int(tm.get("predicted_n") or (j.get("usage") or {}).get("completion_tokens") or 0)
        r["vram_mb"] = _vram()               # what the loaded model really takes on each card
        r["ok"] = True
        return r
    except Exception as ex:
        r["error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
        return r
    finally:
        try:
            tail = [ln.strip() for ln in slog.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            r["note"] = next((ln for ln in tail if ln.startswith(("why:", "using llama.cpp", "the native engine"))), "")[:160]
            if not r.get("ok"):
                r["log_tail"] = " | ".join(tail[-4:])[:400]
        except Exception:
            pass
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(6)

todo = [f for f in files if str(f) not in seen and _gib(f) <= max_gib and only in f.name.lower()]
print(f"{len(files)} chat models found, {len(seen)} already done, {len(todo)} to run", flush=True)
for f in todo:
    r = one(f)
    with res_file.open("a", encoding="utf-8") as o:
        o.write(json.dumps(r) + "\n")
    print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['name']} ({r['gib']} GiB): " + (f"{r.get('backend')}, first answer after {r.get('first_answer_s')} s, {r.get('tok_s')} tok/s, answer {r.get('answer')!r}" if r["ok"] else r.get("error", "")), flush=True)
rows = [json.loads(ln) for ln in res_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
with log.open("w", encoding="utf-8") as o:
    good = [r for r in rows if r["ok"]]
    o.write(f"{len(rows)} models, {len(good)} came up and answered, {sum(1 for r in good if r.get('right'))} answered the simple question right\n\n")
    for r in rows:
        o.write(f"{'ok  ' if r['ok'] else 'FAIL'} {r['gib']:6.1f} GiB  {r['name']}\n     " + (f"{r.get('backend')}; ready {r.get('ready_s')} s; first answer {r.get('first_answer_s')} s; {r.get('tok_s')} tok/s; right {r.get('right')}; {r.get('answer')!r}"
                if r["ok"] else f"{r.get('error')}  [{r.get('log_tail', '')}]") + (f"\n     {r['note']}" if r.get("note") else "") + "\n")
done.write_text("ok")
