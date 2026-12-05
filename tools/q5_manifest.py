"""Write the tensor table the dense native engine loads from: one line per tensor with its absolute file offset.
usage: q5_manifest.py MODEL.gguf OUT.txt"""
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
keys = ["block_count", "nextn_predict_layers", "embedding_length", "feed_forward_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank",
        "full_attention_interval", "rope.freq_base", "attention.layer_norm_rms_epsilon"]
with open(out, "w", encoding="utf-8") as f:
    f.write(f"M {path}\n")
    for k in keys:
        f.write(f"K {k} {kv.get(a + '.' + k, 0)}\n")
    for name, dims, ty, off in tens:
        d = [int(x) for x in dims] + [1]
        f.write(f"T {name} {ty} {d[1]} {d[0]} {start + off} {size[name]}\n")      # rows cols
print(f"{len(tens)} tensors -> {out}")
