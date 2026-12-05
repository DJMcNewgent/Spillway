"""List scale tensors and the softcap key of a GGUF. usage: g4_scales.py MODEL.gguf"""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header  # noqa: E402

kv, tensors, _ = read_header(sys.argv[1])
for k, v in kv.items():
    if "softcap" in k or "shared_kv" in k or "rope" in k or "expert" in k:
        print("K", k, v if not isinstance(v, list) else f"list[{len(v)}] {v[:4]}")
c = Counter()
for name, dims, typ, off in tensors:
    if not name.endswith(".weight"):
        parts = name.split(".")
        key = ".".join(p for p in parts if not p.isdigit())
        c[(key, tuple(dims), typ)] += 1
for k, n in sorted(c.items()):
    print("T", n, k)
