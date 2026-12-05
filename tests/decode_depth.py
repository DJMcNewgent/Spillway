"""Decode speed at different context depths (prompt already in the KV cache)."""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from spillway.native.engine import Engine
MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
eng = Engine(MODEL, ctx=40000)
for depth in (16, 1000, 4000, 16000, 32000):
    ids = [1000 + (i * 7919) % 100000 for i in range(depth)]
    eng.reset(); eng.feed(ids)
    t0 = time.perf_counter(); n = len(eng.generate(64, temperature=0.0)); dt = time.perf_counter() - t0
    print(f"context {depth:6d}: decode {n / dt:6.1f} tok/s ({1000 * dt / n:.2f} ms/token)", flush=True)
eng.close()
