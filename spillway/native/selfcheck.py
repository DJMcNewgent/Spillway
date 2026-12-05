"""Safety net for the native engines: nobody should have to test anything.

Before a model is served natively for the first time on this machine, a separate process loads it on the chosen GPU
and asks it one question with a known answer. If that process fails, crashes, hangs or answers wrong, or the GPU is
not a kind the native engines were built and measured on, Spillway uses llama.cpp for this model from then on and says
so in one line. The result is remembered per model file, GPU and engine build, so the check runs once.

SPILLWAY_NATIVE_RECHECK=1 runs the check again; SPILLWAY_NATIVE_CHECK=0 skips it (development).
python -m spillway.native.selfcheck MODEL GPU   runs the child side by hand."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
QUESTION, ANSWER = "What is the capital of France? Answer with one word.", "paris"
# the native libraries are compiled for these GPU generations only (NVIDIA Ampere and Ada)
TESTED_GPU = re.compile(r"RTX\s*(30|40)\d\d|RTX\s*A[2-6]\d00|RTX\s*\d000\s*Ada|\bA(10|16|40)G?\b|\bL4\b|\bL40S?\b", re.I)


def _state_file() -> Path:
    from . import libs
    return libs.cache_dir() / "native_state.json"


def _key(model: str, gpu_name: str) -> str:
    mp = Path(model)
    from . import libs as _libs
    libs = _libs.all_libs()
    build = max((int(p.stat().st_mtime) for p in libs), default=0)
    return f"{mp.resolve()}|{mp.stat().st_size}|{int(mp.stat().st_mtime)}|{gpu_name}|{build}"


def _load_state() -> dict:
    try:
        return json.loads(_state_file().read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(key: str, ok: bool, why: str):
    st = _load_state()
    st[key] = {"ok": ok, "why": why, "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    if len(st) > 400:                                # old entries (rebuilt engines, moved files) go first
        for k in sorted(st, key=lambda k: st[k].get("when", ""))[: len(st) - 300]:
            del st[k]
    try:
        _state_file().parent.mkdir(parents=True, exist_ok=True)
        _state_file().write_text(json.dumps(st, indent=1), encoding="utf-8")
    except OSError:
        pass


def block(model: str, gpu_name: str, why: str):
    """Remember that the native engine failed for this model here (a load that failed after a passed check)."""
    try:
        _save(_key(model, gpu_name), False, why)
    except OSError:
        pass


def ensure(model: str, gpu: int | None, gpu_name: str, quiet: bool = False) -> tuple[bool, str]:
    """(True, "") when the native engine may serve this model on this GPU, else (False, reason in plain words)."""
    if os.environ.get("SPILLWAY_NATIVE_CHECK", "1") == "0":
        return True, ""
    import importlib.util
    missing = [n for n in ("numpy", "regex", "jinja2") if importlib.util.find_spec(n) is None]
    if missing:          # not a verdict on the engine: nothing is remembered, installing the packages is enough
        return False, ("the native engine needs the Python packages " + ", ".join(missing)
                       + ' (pip install "spillway[native]")')
    if not TESTED_GPU.search(gpu_name or ""):
        return False, f"the native engine is built for RTX 30 and 40 series cards, not {gpu_name or 'this GPU'}"
    try:
        key = _key(model, gpu_name)
    except OSError as ex:
        return False, f"cannot read the model file ({ex})"
    seen = _load_state().get(key)
    if seen and os.environ.get("SPILLWAY_NATIVE_RECHECK") != "1":
        return (True, "") if seen.get("ok") else (False, "the native engine failed its check on this machine earlier (" + str(seen.get("why", ""))[:120] + ")")
    if not quiet:
        print("first use of the native engine for this model here: checking it once (a short load and one question) ...", flush=True)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-m", "spillway.native.selfcheck", str(model), str(-1 if gpu is None else gpu)], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
        out = (r.stdout or "") + (r.stderr or "")
        ok = r.returncode == 0 and "SELFCHECK OK" in out
        why = "" if ok else (next((ln.split("SELFCHECK FAIL:", 1)[1].strip() for ln in out.splitlines() if "SELFCHECK FAIL:" in ln), "")
                             or f"the engine stopped (exit code {r.returncode}): " + " ".join(out.strip().splitlines()[-2:])[:200])
    except subprocess.TimeoutExpired:
        ok, why = False, "the engine did not answer within 15 minutes"
    except Exception as ex:
        ok, why = False, f"the check could not start ({ex})"
    _save(key, ok, why)
    if not quiet:
        print(f"check {'passed' if ok else 'failed'} in {time.time() - t0:.0f} s" + ("" if ok else f": {why}"), flush=True)
    return ok, ("" if ok else "the native engine failed its check on this machine (" + why[:160] + ")")


def _child(model: str, gpu: int) -> int:
    import dataclasses
    from .runtime import Model, Stats
    if os.environ.get("SPILLWAY_SELFCHECK_FAIL") == "1":      # test switch: behave like an engine that does not work here
        print("SELFCHECK FAIL: forced by SPILLWAY_SELFCHECK_FAIL", flush=True)
        return 2
    try:
        m = Model(model, ctx=4096, gpu=gpu)
        ids = m.tok.encode(m.chat.render([{"role": "user", "content": QUESTION}], enable_thinking=False))
        with m.lock:
            text = "".join(m.stream(ids, max_tokens=24, sampling=dataclasses.replace(m.defaults, temperature=0.0), stats=Stats()))
        m.close()
    except BaseException as ex:                      # includes SystemExit from the loader
        print(f"SELFCHECK FAIL: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
        return 2
    if ANSWER in text.lower():
        print("SELFCHECK OK", flush=True)
        return 0
    print(f"SELFCHECK FAIL: wrong answer to a simple question: {text.strip()[:80]!r}", flush=True)
    return 3


if __name__ == "__main__":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    sys.exit(_child(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else -1))
