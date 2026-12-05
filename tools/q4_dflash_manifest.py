"""Tensor manifest of the DFlash2 drafter for the qwen4exp engine (same line format as tools\\q4_manifest.py).
usage: q4_dflash_manifest.py [drafter.gguf] [out]   default out: cache\\q4_dflash_manifest.txt"""
import sys
from pathlib import Path

from gguf import GGUFReader

src = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.8-Flash-Next-GGUF\UD-Q4_K_XL\dflash-Qwen3.8-Flash-Next-Q8_0.gguf")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "cache" / "q4_dflash_manifest.txt"
r = GGUFReader(src)
lines = [f"F 0 {src}"]
for t in r.tensors:
    dims = [int(x) for x in t.shape] + [1, 1, 1]
    lines.append(f"T {t.name} {int(t.tensor_type)} {len(t.shape)} {dims[0]} {dims[1]} {dims[2]} 0 {int(t.data_offset)} {int(t.n_bytes)}")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(r.tensors)} tensors -> {out}")
