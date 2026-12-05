"""Run the reference on one prompt under several readings of the uncertain points; print the top tokens of each and,
when a llama.cpp hidden state file is given, how close every token's final hidden state is to it.
usage: g4_variants.py MODEL.gguf IDS VARIANTS [LLAMA.npy]
(0 base, 1 no expert scale, 2 reciprocal scale, 3 halves swapped, 7 router input without 1/sqrt(width))"""
import sys
import numpy as np
from g4_ref import Ref

m = Ref(sys.argv[1])
print("blocks", m.NL, flush=True)
ids = [int(x) for x in sys.argv[2].split(",")]
ref = np.load(sys.argv[4]).reshape(-1, m.E) if len(sys.argv) > 4 else None
for v in [int(x) for x in sys.argv[3].split(",")]:
    m.var = v; m.pos = 0; m.rng = np.random.default_rng(1)
    m.K = [[] for _ in range(m.NL)]; m.V = [[] for _ in range(m.NL)]
    hs = []
    for i, t in enumerate(ids):
        lg = m.step(t, want_logits=i == len(ids) - 1)
        hs.append(m.last_h.copy())
    np.save(f"../logs/g4_ref_h_v{v}_L{m.NL}.npy", np.stack(hs))
    pr = np.exp(lg - lg.max()); pr /= pr.sum()
    top = np.argsort(-pr)[:5]
    print(f"variant {v}: " + "  ".join(f"{int(j)} {pr[j]:.3f}" for j in top), flush=True)
    if ref is not None:
        for i, h in enumerate(hs[:len(ref)]):
            r = ref[i]
            print(f"   token {i}: cosine {float(h @ r / (np.linalg.norm(h) * np.linalg.norm(r))):.5f}  "
                  f"norms {np.linalg.norm(h):.2f} {np.linalg.norm(r):.2f}  max diff {np.abs(h - r).max():.3f}", flush=True)
