"""qwen4exp: tensor names, numpy shapes and raw data shapes for layers 1 and 3 and the globals; library checks."""
import glob
import sys

import gguf
from gguf import GGUFReader, quants

d = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M")
print("gguf", getattr(gguf, "__version__", "?"), "quant classes:", sorted(k.name for k in quants._type_traits))
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
except Exception as ex:
    print("torch: no", type(ex).__name__)
import numpy as np
print("numpy", np.__version__)
for path in sorted(glob.glob(d + r"\*.gguf")):
    r = GGUFReader(path)
    print(path.split("\\")[-1], len(r.tensors))
    for t in r.tensors:
        n = t.name
        if n.startswith("blk.") and not (n.startswith("blk.1.") or n.startswith("blk.3.")):
            continue
        print(f"  {n:34s} {t.tensor_type.name:8s} ggml dims {[int(x) for x in t.shape]}  data {t.data.shape} {t.data.dtype}")
