"""Compare the native engine's first draft step with the numpy draft reference.
usage: g4_draft_cmp.py OFFSET [REF.npz] [ENGINE.bin]"""
import sys
import numpy as np
off = sys.argv[1] if len(sys.argv) > 1 else "1"
ref = np.load(sys.argv[2] if len(sys.argv) > 2 else "logs/g4_draft_ref.npz")
lg, hn = ref["logits" + off], ref["hnext" + off]
raw = np.fromfile(sys.argv[3] if len(sys.argv) > 3 else "logs/g4_eng_ddump.bin", dtype=np.float32)
elg, ehn = raw[:lg.size], raw[lg.size:]
print(f"draft step 0, position offset {off}: logits max abs difference {float(np.abs(elg - lg).max()):.2e} (largest logit {float(np.abs(lg).max()):.1f}); "
      f"top token {int(elg.argmax())} vs {int(lg.argmax())}; next state relative error {float(np.abs(ehn - hn).max() / np.abs(hn).max()):.2e}")
