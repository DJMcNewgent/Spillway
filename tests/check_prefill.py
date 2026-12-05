"""Batched prefill vs the per-token path (already verified against llama.cpp): same prompt both ways, compare the
next-token distribution, a greedy continuation, and speed."""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.engine import Engine  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
tok = Tokenizer(gguf_meta.read(MODEL, tensors=False))
src = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "server.py").read_text()
text = "Here is a Python module:\n\n" + src + "\n\nQuestion: what does the _chat method return when stream is false? Answer:"


def sm(x):
    x = x.astype(np.float64); e = np.exp(x - x.max()); return e / e.sum()


eng = Engine(MODEL, ctx=8192)
for n in ([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else (40, 700, 2000)):
    ids = tok.encode(text)[:n]
    res = {}
    for mode in ("per-token", "batched"):
        eng.set_batch(mode == "batched")
        eng.reset()
        t0 = time.perf_counter()
        eng.feed(ids)
        dt = time.perf_counter() - t0
        lg = eng.logits()
        gen = eng.generate(24, temperature=0.0)
        res[mode] = (lg, gen, len(ids) / dt)
    a, b = res["per-token"], res["batched"]
    pa, pb = sm(a[0]), sm(b[0])
    kl = float(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30))))
    same = 0
    while same < len(a[1]) and a[1][same] == b[1][same]:
        same += 1
    print(f"{len(ids):5d} tokens: prefill per-token {a[2]:7.0f} tok/s, batched {b[2]:8.0f} tok/s | "
          f"top1 {int(a[0].argmax())} vs {int(b[0].argmax())}, KL {kl:.2e}, max|dlogit| {np.abs(a[0]-b[0]).max():.3f}, "
          f"greedy {same}/24 same")
    if same < 24:   # is the first difference a near tie under the per-token path?
        eng.set_batch(False); eng.reset(); eng.feed(ids + a[1][:same])
        q = sm(eng.logits()); top = np.argsort(-q)[:2]
        print(f"        at step {same}: per-token probs {int(top[0])}={q[top[0]]:.3f}, {int(top[1])}={q[top[1]]:.3f}; "
              f"batched picked {b[1][same]}")
eng.close()
