"""First look at a model file for a new engine: architecture keys, tensor name patterns with shapes and types, and
how many bytes each type holds. usage: nemo_inspect.py MODEL.gguf"""
import re, sys
from collections import Counter, defaultdict
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native import gguf_meta  # noqa: E402

m = gguf_meta.read(sys.argv[1], tensors=True)
arch = m.get("general.architecture")
print("arch", arch, "| name", m.get("general.name"), "| file type", m.get("general.file_type"))
for k, v in m.items():
    if k.startswith("tokenizer") or k.startswith("general."):
        continue
    s = str(v if not hasattr(v, "tolist") else v.tolist())
    print(" ", k, "=", s[:150] + (" ..." if len(s) > 150 else ""))
print("tokenizer:", m.get("tokenizer.ggml.model"), m.get("tokenizer.ggml.pre"), "vocab", len(m.get("tokenizer.ggml.tokens") or []))
ts = m.tensors
by_type, pat = Counter(), defaultdict(list)
names = list(ts)
sizes = {}
offs = sorted((ts[n][2], n) for n in names)
for i, (o, n) in enumerate(offs):
    sizes[n] = (offs[i + 1][0] - o) if i + 1 < len(offs) else 0
for n in names:
    ty, shape, _ = ts[n]
    by_type[ty] += sizes[n]
    pat[re.sub(r"\.\d+\.", ".N.", n)].append((n, ty, tuple(shape)))
print("bytes by type id:", {k: f"{v / 2**30:.2f} GiB" for k, v in sorted(by_type.items())})
print(len(names), "tensors;", len(pat), "name patterns")
for p in sorted(pat):
    v = pat[p]
    kinds = Counter((ty, sh) for _, ty, sh in v)
    print(f"  {p}  x{len(v)}  " + "; ".join(f"type {ty} {list(sh)} x{c}" for (ty, sh), c in kinds.most_common(4)))
