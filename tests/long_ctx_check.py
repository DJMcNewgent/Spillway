"""Greedy continuation and next-token distribution after a long real-text context; run once normally and once with
SPW_V1=1 (old single-pass decode attention) to compare."""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from spillway.native import gguf_meta
from spillway.native.engine import Engine
from spillway.native.tokenizer import Tokenizer
MODEL = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
tok = Tokenizer(gguf_meta.read(MODEL, tensors=False))
root = Path(__file__).resolve().parent.parent
text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((root / "spillway" / "native").glob("*.py")))
ids = (tok.encode(text) * 4)[:12000] + tok.encode("\n\n# Summary of the module above, in one line:\n#")
eng = Engine(MODEL, ctx=16384)
eng.feed(ids)
lg = eng.logits().astype(np.float64)
p = np.exp(lg - lg.max()); p /= p.sum()
gen = eng.generate(32, temperature=0.0)
out = {"n": len(ids), "top5": [[int(i), round(float(p[i]), 4)] for i in np.argsort(-p)[:5]], "gen": gen}
print(json.dumps(out))
Path(sys.argv[1]).write_text(json.dumps(out))
