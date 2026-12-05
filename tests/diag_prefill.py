import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from spillway.native import gguf_meta
from spillway.native.engine import Engine, lib
from spillway.native.tokenizer import Tokenizer
MODEL = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
tok = Tokenizer(gguf_meta.read(MODEL, tensors=False))
text = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "server.py").read_text()
def sm(x):
    x = x.astype(np.float64); e = np.exp(x - x.max()); return e / e.sum()
def kl(a, b):
    return float(np.sum(a * (np.log(a + 1e-30) - np.log(b + 1e-30))))
eng = Engine(MODEL, ctx=8192)
for n in (17, 40, 97, 300, 1100, 2100):
    ids = tok.encode(text)[:n]
    out = {}
    for mode in (0, 1, 2):
        lib().spw_set_batch(eng.h, mode); eng.reset(); eng.feed(ids); out[mode] = sm(eng.logits())
    print(f"{n:5d}: KL(per-token||batched)={kl(out[0], out[1]):.2e}  KL(per-token||batched+gemm-small)={kl(out[0], out[2]):.2e}  "
          f"top1 {out[0].argmax()} {out[1].argmax()} {out[2].argmax()}")
eng.close()
