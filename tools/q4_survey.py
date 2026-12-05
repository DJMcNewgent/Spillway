"""Survey of the Qwen3.8 Flash Next (qwen4exp) GGUF shards: metadata, and bytes per tensor family and per layer."""
import collections
import glob
import re
import sys

from gguf import GGUFReader

d = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M")
fam = collections.Counter(); famn = collections.Counter(); layer = collections.Counter(); types = collections.defaultdict(collections.Counter)
total = 0
for i, path in enumerate(sorted(glob.glob(d + r"\*.gguf"))):
    r = GGUFReader(path)
    if i == 0:
        for k, f in r.fields.items():
            if k.startswith("tokenizer.") and k not in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
                continue
            try:
                v = f.contents()
            except Exception:
                v = "?"
            if isinstance(v, (list, tuple)):
                s = f"[{len(v)}] {list(v)[:12]}" + (" ..." if len(v) > 12 else "")
                if len(v) > 12 and len(set(v)) <= 6:
                    s += f"  values {dict(collections.Counter(v))}"
            else:
                s = str(v)[:100]
            print(f"{k} = {s}")
    for t in r.tensors:
        n = int(t.n_bytes); total += n
        m = re.match(r"blk\.(\d+)\.(.*)", t.name)
        key = m.group(2) if m else t.name
        fam[key] += n; famn[key] += 1; types[key][t.tensor_type.name] += 1
        if m:
            layer[int(m.group(1))] += n
print(f"\ntotal tensor bytes {total / 2**30:.2f} GiB")
for k, n in fam.most_common():
    print(f"{k:28s} x{famn[k]:3d} {n / 2**30:8.3f} GiB  {dict(types[k])}")
print("per layer GiB:", " ".join(f"{i}:{layer[i] / 2**30:.2f}" for i in sorted(layer)))
