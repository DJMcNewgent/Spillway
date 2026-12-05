"""Scoreboard: for each model, stock llama-server (only -m MODEL) against `spillway run MODEL` (nothing else).

Both servers answer the same requests (the tuner's warm up plus its chat and code edit prompts, temperature 0.6,
seed 7, thinking off) and the speeds are read from each server's own timings.
Usage: py -3.13 tools/scoreboard.py [name filter]      writes logs/scoreboard.json, logs/scoreboard.log, .done"""
import json, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.bench import PROMPTS  # noqa: E402
from spillway.llama import find_binary  # noqa: E402

M = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS"))
MODELS = [
    M + r"\lmstudio\unsloth\Qwen3-VL-8B-Instruct-GGUF\Qwen3-VL-8B-Instruct-Q4_K_S.gguf",
    M + r"\wan-ckpts\llm\gemma-4-E4B-it-heretic\gemma-4-E4B-it-heretic-Q4_K_M.gguf",
    M + r"\VJS-Qwen3-4x8B-MoE\VJS-Qwen3-4x8B-MoE-Q4_K_M.gguf",
    M + r"\lmstudio\unsloth\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_S.gguf",
    M + r"\lmstudio\lmstudio-community\gemma-4-26B-A4B-it-GGUF\gemma-4-26B-A4B-it-Q4_K_M.gguf",
    M + r"\lmstudio\lmstudio-community\gemma-4-31B-it-GGUF\gemma-4-31B-it-Q4_K_M.gguf",
    M + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf",
]
logdir = root / "logs" / "scoreboard"
logdir.mkdir(parents=True, exist_ok=True)
LOG, OUT, DONE = root / "logs" / "scoreboard.log", root / "logs" / "scoreboard.json", root / "logs" / "scoreboard.done"
DONE.unlink(missing_ok=True)
server = find_binary("llama-server")


def say(msg):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def resources_ok(size_gb):
    """Skip a model when something else is using the GPUs or there is not enough free RAM."""
    import psutil
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    for line in out:
        name, used = [x.strip() for x in line.split(",")]
        limit = 4500 if "3090" in name else 1500          # the 3090 Ti drives the display
        if int(used) > limit:
            return f"{name} has {int(used)} MiB in use by something else"
    free = psutil.virtual_memory().available / 2**30
    if free < size_gb + 10:
        return f"only {free:.0f} GB of RAM free"
    return ""


def measure(port):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    def ask(prompt, n, seed):
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.6, "top_p": 0.95,
                "seed": seed, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())

    ask("Say hello in five words.", 24, 0)
    gen_tok = gen_ms = pp_tok = pp_ms = 0.0
    drafted = accepted = 0
    per = {}
    for name, prompt, n in (PROMPTS[0], PROMPTS[2]):
        r = ask(prompt, n, 7)
        t = r.get("timings") or (r.get("usage") or {}).get("timings") or {}
        pn = t.get("predicted_n", 0)
        pms = t.get("predicted_ms") or (pn / t["predicted_per_second"] * 1000 if t.get("predicted_per_second") else 0)
        gen_tok, gen_ms = gen_tok + pn, gen_ms + pms
        if t.get("prompt_n", 0) > 200:
            pp_tok += t["prompt_n"]
            pp_ms += t.get("prompt_ms") or (t["prompt_n"] / t["prompt_per_second"] * 1000 if t.get("prompt_per_second") else 0)
        drafted += t.get("draft_n", 0) or 0
        accepted += t.get("draft_n_accepted", 0) or 0
        per[name] = round(pn / pms * 1000, 1) if pms else 0.0
    res = {"decode": round(gen_tok / gen_ms * 1000, 1) if gen_ms else 0.0,
           "prompt": round(pp_tok / pp_ms * 1000) if pp_ms else 0, "per_prompt": per}
    if drafted:
        res["draft_accept"] = round(accepted / drafted, 2)
    return res


def serve_and_measure(argv, log_path, wait_s):
    port = free_port()
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(argv + ["--port", str(port)], cwd=root, stdout=lf, stderr=subprocess.STDOUT)
        try:
            while True:
                if proc.poll() is not None:
                    return {"error": f"exited with code {proc.returncode} before it was ready"}
                if time.time() - t0 > wait_s:
                    return {"error": f"not ready after {wait_s} s"}
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(2)
            ready = time.time() - t0
            res = measure(port)
            res["ready_s"] = round(ready)
            return res
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        finally:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            time.sleep(4)


def from_log(path, pattern):
    m = re.findall(pattern, Path(path).read_text(encoding="utf-8", errors="replace"))
    return m[-1] if m else ""


rows = []
flt = sys.argv[1].lower() if len(sys.argv) > 1 else ""
for model in MODELS:
    name = Path(model).name
    if flt and flt not in name.lower():
        continue
    size = Path(model).stat().st_size / 2**30
    row = {"model": name, "size_gb": round(size, 1)}
    why = resources_ok(size)
    if why:
        row["skipped"] = why
        say(f"SKIP {name}: {why}")
        rows.append(row)
        continue
    say(f"{name}: stock llama-server ...")
    lp = logdir / (name + ".stock.log")
    row["stock"] = serve_and_measure([server, "-m", model, "--host", "127.0.0.1"], lp, 600)
    row["stock"]["ctx"] = from_log(lp, r"n_ctx_slot = (\d+)")
    say(f"   stock: {row['stock']}")
    why = resources_ok(size)
    if why:
        row["skipped"] = why
        say(f"SKIP spillway run for {name}: {why}")
        rows.append(row)
        continue
    say(f"{name}: spillway run ...")
    lp = logdir / (name + ".spillway.log")
    row["spillway"] = serve_and_measure([sys.executable, "-u", "-m", "spillway", "run", model], lp, 1200)
    row["spillway"]["ctx"] = from_log(lp, r"n_ctx_slot = (\d+)") or from_log(lp, r"context (\d+)")
    row["spillway"]["settings"] = (from_log(lp, r"Best: (.+?)  ->") or from_log(lp, r"Using tuned profile: (.+?), [\d.]+ tok/s")
                                   or from_log(lp, r"backend: (native engine[^\n,]*)"))
    row["spillway"]["first_run_tuned"] = "First run of this model" in lp.read_text(encoding="utf-8", errors="replace")
    say(f"   spillway: {row['spillway']}")
    rows.append(row)
    OUT.write_text(json.dumps(rows, indent=2))
OUT.write_text(json.dumps(rows, indent=2))
DONE.write_text("ok")
say("DONE")
