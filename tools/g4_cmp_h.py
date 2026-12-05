"""Compare two saved sets of hidden states token by token. usage: g4_cmp_h.py A.npy B.npy"""
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
a = a.reshape(-1, a.shape[-1]); b = b.reshape(-1, b.shape[-1])
for i in range(min(len(a), len(b))):
    x, y = a[i], b[i]
    print(f"token {i}: cosine {float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))):.5f}  norms {np.linalg.norm(x):.2f} {np.linalg.norm(y):.2f}  max diff {np.abs(x - y).max():.3f}")
