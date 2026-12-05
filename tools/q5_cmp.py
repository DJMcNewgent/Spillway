"""Compare the dense engine's dump (logs/q5_eng_dump.bin) with the numpy reference (logs/q5_ref_dump.npz):
the residual after the mixer and after the whole block of every layer, then the logits, for the last prompt token."""
from pathlib import Path
import numpy as np

logs = Path(__file__).resolve().parent.parent / "logs"
ref = np.load(logs / "q5_ref_dump.npz")
mix, res, lg = ref["mix"], ref["res"], ref["logits"]
NL, E = mix.shape
raw = np.fromfile(logs / "q5_eng_dump.bin", dtype=np.float32)
eng = raw[:2 * NL * E].reshape(NL, 2, E)
elg = raw[2 * NL * E:]


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


worst, first_bad = 0.0, None
for il in range(NL):
    a, b = rel(eng[il, 0], mix[il]), rel(eng[il, 1], res[il])
    worst = max(worst, a, b)
    if first_bad is None and max(a, b) > 0.02:
        first_bad = il
    if il < 4 or il % 8 == 7 or max(a, b) > 0.02:
        print(f"layer {il:2d} ({'attention' if (il + 1) % 4 == 0 else 'delta net'}): after mixer {a:.2e}   after block {b:.2e}")
print(f"worst relative error over all layers: {worst:.2e}" + ("" if first_bad is None else f"   FIRST BAD LAYER {first_bad}"))
p, q = np.exp(lg - lg.max()), np.exp(elg - elg.max())
p /= p.sum(); q /= q.sum()
print(f"logits relative error {rel(elg, lg):.2e}; top token ref {int(lg.argmax())} ({p.max():.3f}) engine {int(elg.argmax())} ({q.max():.3f}); "
      f"probability gap {0.5 * np.abs(p - q).sum():.4f}")
