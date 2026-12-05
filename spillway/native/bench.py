"""spillway bench (native engine): prefill and decode speed of the native engine, optionally next to llama-bench on the same GPU."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import planner


def _llama_bench(model: str, gpu: int, n_prompt: int, n_gen: int):
    sd = planner.spillway_dir()
    exe = None
    if sd:
        try:
            cfg = json.loads((sd / "spillway.json").read_text())
            d = Path(cfg.get("llama_dir", "llama.cpp-cuda"))
            d = d if d.is_absolute() else sd / d
            for name in ("llama-bench.exe", "llama-bench"):
                if (d / name).exists():
                    exe = d / name
        except Exception:
            pass
    if not exe:
        print("llama-bench not found (run: spillway fetch-llama); skipping the comparison")
        return None
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [str(exe), "-m", model, "-ngl", "99", "-fa", "1", "-p", str(n_prompt), "-n", str(n_gen), "-r", "3", "-o", "json"]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    try:
        rows = json.loads(out.stdout)
    except Exception:
        print("llama-bench output not understood:\n" + (out.stdout + out.stderr)[-2000:])
        return None
    res = {}
    for r in rows:
        if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
            res["pp"] = r["avg_ts"]
        elif r.get("n_gen", 0) > 0:
            res["tg"] = r["avg_ts"]
    return res


def run_bench(a):
    from .runtime import Model
    c = planner.choose(a.model, ctx=a.ctx or 8192, gpu=a.gpu, backend="native")
    print(c.describe(), flush=True)
    m = Model(a.model, ctx=a.ctx or 8192, gpu=c.gpu)
    e = m.engine
    print(f"loaded in {m.load_s:.1f} s on {e.info['device_name']}")
    prompt = [1000 + (i * 7919) % 100000 for i in range(a.prompt)]
    pp = []
    for _ in range(5):          # best of 5: the first runs pay for kernel loading
        e.reset()
        t0 = time.perf_counter()
        e.feed(prompt)
        pp.append(a.prompt / (time.perf_counter() - t0))
    e.set_spec(False)      # synthetic tokens loop, which drafts would turn into a flattering number; measure the plain step
    tg = []
    for _ in range(3):
        e.reset()
        e.feed(prompt[:16])
        t0 = time.perf_counter()
        n = len(e.generate(a.gen, temperature=0.0))
        tg.append(n / (time.perf_counter() - t0))
    res = {"pp": max(pp), "tg": sorted(tg)[1]}
    print(f"native  prefill {res['pp']:8.1f} tok/s ({a.prompt} tokens)   decode {res['tg']:7.1f} tok/s ({a.gen} tokens, drafts off)")
    print("        drafts add to this on real text: run tests\\mtp_bench.py for per task numbers")
    m.close()
    if a.vs_llama:
        print("running llama-bench on the same GPU ...", flush=True)
        ref = _llama_bench(a.model, c.gpu, a.prompt, a.gen)
        if ref:
            print(f"llama   prefill {ref.get('pp', 0):8.1f} tok/s               decode {ref.get('tg', 0):7.1f} tok/s")
            if ref.get("tg"):
                print(f"decode speedup {res['tg'] / ref['tg']:.2f}x, prefill ratio {res['pp'] / ref['pp']:.2f}x")
    return res
