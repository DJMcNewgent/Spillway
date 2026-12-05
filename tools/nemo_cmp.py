"""Compare two dumps of the Nemotron forward pass (block outputs then logits of the last prompt token):
the reference (tools/nemo_ref.py --dump) against the engine (nemo_engine --dump).
usage: nemo_cmp.py REF.bin ENGINE.bin [width=4096] [vocab=131072]"""
import sys
import numpy as np
a, b = np.fromfile(sys.argv[1], np.float32), np.fromfile(sys.argv[2], np.float32)
E = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
V = int(sys.argv[4]) if len(sys.argv) > 4 else 131072
if a.size != b.size:
    raise SystemExit(f"sizes differ: {a.size} and {b.size}")
nb = (a.size - V) // E
worst, first_bad = 0.0, None
for i in range(nb):
    x, y = a[i * E:(i + 1) * E], b[i * E:(i + 1) * E]
    r = float(np.abs(x - y).max() / (np.abs(x).max() + 1e-30))
    worst = max(worst, r)
    if first_bad is None and r > 1e-3:
        first_bad = i
    if i < 4 or r > 1e-3 and i == first_bad:
        print(f"block {i}: relative error {r:.3g}")
la, lb = a[-V:], b[-V:]
print(f"{nb} blocks, worst relative error {worst:.3g}" + ("" if first_bad is None else f"; first block over 1e-3: {first_bad}"))
print(f"logits: relative error {float(np.abs(la - lb).max() / np.abs(la).max()):.3g}; top token {int(la.argmax())} and {int(lb.argmax())}")