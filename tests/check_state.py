"""State left by batched prefill: after the prompt, feed 3 more tokens one at a time (per-token path) and compare the
logits with a run that took every token through the per-token path. A wrong recurrent state, conv state or KV cache
shows up here even when the logits at the end of the prompt are right. usage: check_state.py [model] [n,n,...]"""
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
sizes = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [100, 700, 1990, 2000, 2048, 3000]
tok = Tokenizer(gguf_meta.read(MODEL, tensors=False))
src = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "server.py").read_text()
allids = tok.encode("Here is a Python module:\n\n" + src + "\n\n" + src)


def sm(x):
    x = x.astype(np.float64); e = np.exp(x - x.max()); return e / e.sum()


eng = Engine(MODEL, ctx=8192)
for n in sizes:
    ids, extra = allids[:n], allids[n:n + 3]
    out = {}
    for mode in ("per-token", "batched"):
        eng.set_batch(mode == "batched")
        eng.reset()
        eng.feed(ids)
        lg = [eng.logits().copy()]
        for x in extra:
            eng.feed([x])
            lg.append(eng.logits().copy())
        out[mode] = lg
    row = []
    for a, b in zip(out["per-token"], out["batched"]):
        pa, pb = sm(a), sm(b)
        row.append(f"KL {float(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30)))):.1e} top1 {'same' if a.argmax() == b.argmax() else 'DIFF'}")
    print(f"{n:5d} tokens: at prompt end {row[0]} | +1 {row[1]} | +2 {row[2]} | +3 {row[3]}", flush=True)
eng.close()
