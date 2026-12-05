"""Compare the drafter's inject output of the engine (--dftdump) with the reference (nemo_dft_ref.py --dump):
context features g, then keys and values of each drafter block. usage: nemo_dft_cmp.py REF ENGINE [E] [KD]"""
import sys
import numpy as np
E, KD = (int(sys.argv[3]) if len(sys.argv) > 3 else 4096), (int(sys.argv[4]) if len(sys.argv) > 4 else 256)
A, B = np.fromfile(sys.argv[1], np.float32, offset=4), np.fromfile(sys.argv[2], np.float32, offset=4)
n = int(np.fromfile(sys.argv[1], np.int32, 1)[0]); assert n == int(np.fromfile(sys.argv[2], np.int32, 1)[0]) and A.size == B.size, (A.size, B.size)
def show(name, a, b):
    a, b = a.reshape(n, -1), b.reshape(n, -1)
    err = np.abs(a - b).max(1) / np.maximum(np.abs(a).max(1), 1e-9)
    print(f"{name}: worst relative error {err.max():.3g} (position {int(err.argmax())}), median {np.median(err):.3g}")
o = n * E; show("context features", A[:o], B[:o]); il = 0
while o < A.size:
    show(f"block {il} keys", A[o:o + n * KD], B[o:o + n * KD]); o += n * KD
    show(f"block {il} values", A[o:o + n * KD], B[o:o + n * KD]); o += n * KD; il += 1
