"""Compare the native Gemma 4 engine's dump with the numpy reference, block by block.
usage: g4_cmp.py [REF.npz] [ENGINE.bin]"""
import sys
import numpy as np

ref = np.load(sys.argv[1] if len(sys.argv) > 1 else "logs/g4_ref_dump.npz")
mix, res, lg = ref["mix"], ref["res"], ref["logits"]
NL, E = mix.shape
raw = np.fromfile(sys.argv[2] if len(sys.argv) > 2 else "logs/g4_eng_dump.bin", dtype=np.float32)
blk = raw[:NL * 2 * E].reshape(NL, 2, E); elg = raw[NL * 2 * E:]
worst = 0.0; first_bad = None
for il in range(NL):
    for j, (name, r) in enumerate((("after attention", mix[il]), ("block output", res[il]))):
        err = float(np.abs(blk[il, j] - r).max() / (np.abs(r).max() + 1e-9))
        worst = max(worst, err)
        if err > 1e-3 and first_bad is None:
            first_bad = (il, name, err)
        if il < 2 or il == NL - 1:
            print(f"block {il:2d} {name:16s} relative error {err:.2e}")
print(f"worst relative error over {NL} blocks: {worst:.2e}")
if first_bad:
    print(f"FIRST MISMATCH: block {first_bad[0]} {first_bad[1]} ({first_bad[2]:.2e})")
print(f"logits: max abs difference {float(np.abs(elg - lg).max()):.2e}; top token {int(elg.argmax())} vs {int(lg.argmax())}")
