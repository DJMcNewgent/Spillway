"""Test vectors for engine/q4_kernels.inc: for one matrix of every weight format in the qwen4exp file, the raw GGUF
bytes, a random x, and y = dequantize(W) @ x from gguf-py. Output: logs/q4kt/<name>.bin
layout: int32 type, rows, K, row_bytes; raw bytes; float32 x[K]; float32 y[rows]"""
import glob
from pathlib import Path

import numpy as np
from gguf import GGUFReader, quants

d = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M")
out = Path(__file__).resolve().parent.parent / "logs" / "q4kt"
out.mkdir(parents=True, exist_ok=True)
T = {}
for p in sorted(glob.glob(d + r"\*.gguf")):
    for t in GGUFReader(p).tensors:
        T[t.name] = t
cases = [("iq3s", "blk.1.ffn_gate_exps.weight", 5), ("iq3xxs", "blk.7.ffn_gate_exps.weight", 5), ("iq2s", "blk.3.ffn_gate_exps.weight", 5),
         ("iq2xs", "blk.0.ffn_gate_exps.weight", 5), ("iq4nl", "blk.1.ffn_down_exps.weight", 5), ("q8", "blk.1.ffn_gate_shexp.weight", None),
         ("q6k", "output.weight", slice(1000, 1512)), ("f32", "blk.1.ffn_gate_inp.weight", None)]
rng = np.random.default_rng(0)
for name, tn, pick in cases:
    t = T[tn]
    raw = t.data if pick is None else t.data[pick]
    raw = np.ascontiguousarray(raw)
    w = quants.dequantize(raw, t.tensor_type).astype(np.float32) if t.tensor_type.name != "F32" else raw.astype(np.float32)
    rows, K = w.shape
    x = rng.standard_normal(K).astype(np.float32)
    y = (w.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    rb = raw.nbytes // rows
    with open(out / f"{name}.bin", "wb") as f:
        f.write(np.array([int(t.tensor_type), rows, K, rb], np.int32).tobytes())
        f.write(raw.tobytes()); f.write(x.tobytes()); f.write(y.tobytes())
    print(f"{name:7s} {tn:30s} type {int(t.tensor_type):2d} rows {rows} K {K} row bytes {rb}  |y| max {np.abs(y).max():.3f}")
