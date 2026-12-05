"""Writes the tensor manifest the qwen4exp engine loads: for every tensor its type, dims, shard and byte offset,
plus the PLE hash constants. Output: cache\q4_manifest.txt (or argv[2]).
lines:  F <index> <path>   |   T <name> <type> <nd> <d0> <d1> <d2> <file> <offset> <bytes>   |   PLE_OFF ... / PLE_VOC ..."""
import glob
import sys
from pathlib import Path

from gguf import GGUFReader

d = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "cache" / "q4_manifest.txt"
out.parent.mkdir(parents=True, exist_ok=True)
lines, n = [], 0
for fi, path in enumerate(sorted(glob.glob(d + r"\*.gguf"))):
    r = GGUFReader(path)
    lines.append(f"F {fi} {path}")
    if fi == 0:
        lines.append("PLE_OFF " + " ".join(str(int(x)) for x in r.fields["qwen4exp.ple.head_offsets"].contents()))
        lines.append("PLE_VOC " + " ".join(str(int(x)) for x in r.fields["qwen4exp.ple.head_vocab_sizes"].contents()))
    for t in r.tensors:
        dims = [int(x) for x in t.shape] + [1, 1, 1]
        lines.append(f"T {t.name} {int(t.tensor_type)} {len(t.shape)} {dims[0]} {dims[1]} {dims[2]} {fi} {int(t.data_offset)} {int(t.n_bytes)}")
        n += 1
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{n} tensors -> {out}")
