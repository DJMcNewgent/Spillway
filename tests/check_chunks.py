"""Long prompts: the same tokens fed per token, batched in one call, and batched in two calls split at different places.
Prints KL(per-token || variant) and the top-2 tokens at the end of the prompt. usage: check_chunks.py [model] [n,n,...]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.engine import Engine  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
sizes = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2000, 3000, 3003]
tok = Tokenizer(gguf_meta.read(MODEL, tensors=False))
src = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "server.py").read_text()
allids = tok.encode("Here is a Python module:\n\n" + src + "\n\n" + src)


def sm(x):
    x = x.astype(np.float64); e = np.exp(x - x.max()); return e / e.sum()


def desc(p):
    top = np.argsort(-p)[:2]
    return f"{int(top[0])}={p[top[0]]:.3f} {int(top[1])}={p[top[1]]:.3f}"


eng = Engine(MODEL, ctx=8192)
for n in sizes:
    ids = allids[:n]
    eng.set_batch(False); eng.reset(); eng.feed(ids)
    ref = sm(eng.logits())
    nxt = allids[n]        # the text repeats, so the real next token should be likely
    print(f"{n} tokens  real next token {nxt}  per-token: {desc(ref)}  p(real) {ref[nxt]:.3f}", flush=True)
    eng.set_batch(True)
    for name, cuts in (("one call", []), ("split 1500", [1500]), ("split 1000", [1000]), ("split n-700", [n - 700]), ("split n-40", [n - 40])):
        eng.reset()
        prev = 0
        for c in cuts + [n]:
            eng.feed(ids[prev:c]); prev = c
        p = sm(eng.logits())
        kl = float(np.sum(ref * (np.log(ref + 1e-30) - np.log(p + 1e-30))))
        print(f"    batched {name:12s}: KL {kl:.1e}  {desc(p)}  p(real) {p[nxt]:.3f}", flush=True)
eng.close()
