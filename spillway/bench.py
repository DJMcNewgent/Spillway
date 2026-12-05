"""End-to-end benchmark through llama-server.

llama-bench cannot measure the MoE expert cache (it needs real routing on real text) or
speculative decoding, and it never allocates the full context. So every candidate is
measured the way you will actually use it: start llama-server with the exact settings,
send a few realistic requests, read the server's own timings, shut it down.

A run that fails to load (out of memory) or exits early is reported as such, which also
proves the full context really fits before a profile is saved.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .llama import render_args, ROOT

LOGS = ROOT / "profiles" / "logs"

CODE_SNIPPET = '''
def load_trades(path):
    rows = []
    with open(path) as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != len(header):
                continue
            row = dict(zip(header, parts))
            row["qty"] = int(row["qty"])
            row["price"] = float(row["price"])
            rows.append(row)
    return rows


def summarize(rows):
    by_symbol = {}
    for r in rows:
        s = by_symbol.setdefault(r["symbol"], {"qty": 0, "notional": 0.0, "trades": 0})
        s["qty"] += r["qty"]
        s["notional"] += r["qty"] * r["price"]
        s["trades"] += 1
    for sym, s in by_symbol.items():
        s["avg_price"] = s["notional"] / s["qty"] if s["qty"] else 0.0
    return by_symbol


def print_report(summary):
    for sym in sorted(summary):
        s = summary[sym]
        print(f"{sym:<8} trades={s['trades']:<5} qty={s['qty']:<8} avg={s['avg_price']:.2f}")


if __name__ == "__main__":
    import sys
    rows = load_trades(sys.argv[1])
    print_report(summarize(rows))
'''

# A mix that looks like real use: an explanation, fresh code, and an edit of existing code
# (the edit has a long prompt for prefill speed and lots of repeated text, where n-gram and
# MTP drafting shine).
PROMPTS = [
    ("chat", "Explain in about 250 words how a heat pump can heat a house in winter.", 320),
    ("code", "Write a Python function that merges overlapping time intervals given as a list of "
             "(start, end) tuples. Include type hints, a docstring and three example calls.", 320),
    ("edit", "Add type hints and docstrings to every function in this file. Return the complete "
             "file and keep all logic identical.\n```python" + CODE_SNIPPET * 3 + "```", 400),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ConnectionError):
        return False


def _classify_failure(log: str) -> str:
    low = log.lower()
    if any(k in low for k in ("out of memory", "failed to allocate", "cudamalloc failed", "unable to allocate",
                              "erroroutofdevicememory", "not enough memory")):
        return "out of memory"
    m = re.findall(r"(?:error|invalid)[^\n]{0,160}", log, re.I)
    return m[-1] if m else "server exited"


def _over_budget(limit: dict | None) -> str | None:
    """limit: {GPU index: MiB the card has}. Returns a sentence when a card holds more than it has
    (possible in a simulation, and on Windows where the overflow goes to slow shared memory)."""
    if not limit:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        for line in out.strip().splitlines():
            i, used = (int(x) for x in line.split(","))
            if i in limit and used > limit[i] - 200:
                return f"GPU {i} holds {used} MiB and the card has {limit[i]} MiB|{used - limit[i] + 500}"
    except Exception:
        pass
    return None


def run(server: str, settings: dict, model_path: str, caps: dict, label: str = "run",
        load_timeout: int = 1800, quick: bool = False, verbose: bool = False, greedy: bool = False,
        vram_limit: dict | None = None, time_cap_ms: int = 0) -> dict:
    """Start llama-server with these settings, measure, stop. Returns tg/pp tok/s and draft stats."""
    port = _free_port()
    argv = [server] + render_args(settings, model_path, caps) + ["--host", "127.0.0.1", "--port", str(port)]
    if caps.get("no_webui"):
        argv.append("--no-webui")
    env = dict(os.environ, **(settings.get("env") or {}))
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / (re.sub(r"[^\w.-]+", "_", label)[:80] + ".log")
    if verbose:
        from .llama import quote_cmd
        print("   $", quote_cmd(argv), flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            while not _healthy(port):
                if proc.poll() is not None:
                    logf.flush()
                    txt = log_path.read_text(encoding="utf-8", errors="replace")
                    return {"error": _classify_failure(txt), "log": str(log_path)}
                if time.time() - t0 > load_timeout:
                    return {"error": "timeout while loading", "log": str(log_path)}
                time.sleep(1.0)
            load_s = time.time() - t0
            logf.flush()
            over = _over_budget(vram_limit)
            if over:
                return {"error": "out of memory", "detail": over.split("|")[0], "over_mb": int(over.split("|")[1]),
                        "log": str(log_path)}
            bad = re.search(r"failed to initialize speculative decoding context[^\n]*",
                            log_path.read_text(encoding="utf-8", errors="replace"))
            if bad:          # the server still starts, silently without drafting: do not report it as a result
                return {"error": "draft model rejected: " + bad.group(0)[-140:], "log": str(log_path)}
            url = f"http://127.0.0.1:{port}/v1/chat/completions"

            def ask(prompt: str, n: int, seed: int) -> dict:
                body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                        "temperature": 0.6, "top_p": 0.95, "seed": seed, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False}}
                if time_cap_ms and n > 24:      # first run of a model: a slow machine must not spend minutes per test
                    body["t_max_predict_ms"] = int(time_cap_ms)
                if greedy:      # how FLE (and most published speed numbers) measure
                    body.update(temperature=0.0, top_k=1)
                t = time.time()
                r = _post(url, body, timeout=900)
                r["_wall"] = time.time() - t
                return r

            # warm-up: fills the expert cache and the OS page cache, lets CUDA graphs build
            ask("Say hello in five words.", 24, 0)
            prompts = [PROMPTS[0], PROMPTS[2]] if quick else PROMPTS    # always include the long prompt
            gen_tok = gen_ms = 0.0
            pp_tok = pp_ms = 0.0
            drafted = accepted = 0
            per = {}
            for name, prompt, n in prompts:
                r = ask(prompt, n, 7)
                t = r.get("timings") or {}
                pn, pms = t.get("predicted_n", 0), t.get("predicted_ms", 0.0)
                if not pn:     # no timings block: fall back to usage + wall clock
                    pn = (r.get("usage") or {}).get("completion_tokens", 0)
                    pms = r["_wall"] * 1000
                gen_tok += pn
                gen_ms += pms
                if t.get("prompt_n", 0) > 200:
                    pp_tok += t["prompt_n"]
                    pp_ms += t.get("prompt_ms", 0.0)
                drafted += t.get("draft_n", 0) or 0
                accepted += t.get("draft_n_accepted", 0) or 0
                per[name] = round(pn / pms * 1000, 1) if pms else 0.0
            res = {"tg": round(gen_tok / gen_ms * 1000, 2) if gen_ms else 0.0,
                   "pp": round(pp_tok / pp_ms * 1000, 1) if pp_ms else 0.0,
                   "per_prompt": per, "load_s": round(load_s, 1), "log": str(log_path)}
            if drafted:
                res["draft_accept"] = round(accepted / drafted, 3)
            return res
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            return {"error": f"request failed: {e}", "log": str(log_path)}
        finally:
            _stop(proc)


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)
    time.sleep(2)     # let the driver release VRAM before the next candidate loads
