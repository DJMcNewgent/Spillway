"""Compares the qwen4exp engine's dump (q4_engine.exe --dump) with the numpy reference's (q4_ref.py --dump):
residual after every layer for the last prompt token, then the logits. usage: q4_cmp.py engine.bin ref.npz"""
import sys

import numpy as np

eng = np.fromfile(sys.argv[1], dtype=np.float32)
ref = np.load(sys.argv[2])
NL, HD = ref["res"].shape
er = eng[:NL * HD].reshape(NL, HD)
el = eng[NL * HD:]
worst = 0.0
for il in range(NL):
    d = np.abs(er[il] - ref["res"][il]).max()
    s = np.abs(ref["res"][il]).max()
    worst = max(worst, d / s)
    if il < 4 or il % 8 == 7 or d / s > 1e-2:
        print(f"layer {il:2d}: max |diff| {d:.3e}  max |ref| {s:.3e}  relative {d / s:.2e}")
print(f"residual: worst relative difference over {NL} layers {worst:.2e}")
if len(el) == len(ref["logits"]):
    pa = np.exp(ref["logits"].astype(np.float64) - ref["logits"].max()); pa /= pa.sum()
    pb = np.exp(el.astype(np.float64) - el.max()); pb /= pb.sum()
    kl = float(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30))))
    print(f"logits: max |diff| {np.abs(el - ref['logits']).max():.3e}, KL {kl:.2e}, top-1 {int(pa.argmax())} vs {int(pb.argmax())}, "
          f"p(top) {pa.max():.4f} vs {pb.max():.4f}")
