"""Cut single weight tensors out of a GGUF for kernel benchmarks.
Usage: py -3.13 tools/dense_extract.py MODEL.gguf   -> cache/dense_<name>.bin plus cache/dense_list.txt (name rows cols type)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header

root = Path(__file__).resolve().parent.parent
kv, tens, start = read_header(sys.argv[1])
want = ["blk.10.ffn_gate.weight", "blk.10.ffn_down.weight", "blk.10.attn_qkv.weight"]
by = {t[0]: t for t in tens}
(root / "cache").mkdir(exist_ok=True)
lines = []
with open(sys.argv[1], "rb") as f:
    order = sorted(tens, key=lambda t: t[3])
    nxt = {a[0]: b[3] for a, b in zip(order, order[1:])}
    for name in want:
        _, dims, ty, off = by[name]
        cols, rows = int(dims[0]), int(dims[1])
        n = nxt[name] - off
        f.seek(start + off)
        out = root / "cache" / ("dense_" + name.replace(".", "_") + ".bin")
        out.write_bytes(f.read(n))
        lines.append(f"{out.name} {rows} {cols} {ty} {n}")
        print(name, "rows", rows, "cols", cols, "type id", ty, "bytes", n, "(Q4_K is 12, needs", rows * cols // 256 * 144, ")")
(root / "cache" / "dense_list.txt").write_text("\n".join(lines) + "\n")
