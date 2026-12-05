"""Write the tensor table the Gemma 4 native engine loads from: one line per tensor with its absolute file offset.
Lines: M path / K key value (per block lists become key.<block>) / T name type rows cols experts offset nbytes
usage: g4_manifest.py MODEL.gguf OUT.txt [--show]"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header

path, out = sys.argv[1], sys.argv[2]
kv, tens, start = read_header(path)
a = kv["general.architecture"]
order = sorted(tens, key=lambda t: t[3])
size = {x[0]: y[3] - x[3] for x, y in zip(order, order[1:])}
size[order[-1][0]] = os.path.getsize(path) - start - order[-1][3]
keys = ["context_length", "block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
        "attention.key_length", "attention.key_length_swa", "attention.sliding_window", "attention.sliding_window_pattern",
        "rope.freq_base", "rope.freq_base_swa", "attention.layer_norm_rms_epsilon", "expert_count", "expert_used_count",
        "expert_feed_forward_length", "final_logit_softcapping"]
with open(out, "w", encoding="utf-8") as f:
    f.write(f"M {path}\n")
    for k in keys:
        v = kv.get(a + "." + k, 0)
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                f.write(f"K {k}.{i} {float(x)}\n")
        else:
            f.write(f"K {k} {float(v)}\n")
    for name, dims, ty, off in tens:
        d = [int(x) for x in dims]
        rows, cols, ne = (1, d[0], 1) if len(d) == 1 else (d[1], d[0], d[2] if len(d) > 2 else 1)
        f.write(f"T {name} {ty} {rows} {cols} {ne} {start + off} {size[name]}\n")
        if "--show" in sys.argv and (name.startswith(("blk.0.", "blk.5.")) or not name.startswith("blk.")):
            print(name, ty, rows, cols, ne)
print(f"{len(tens)} tensors -> {out}")
