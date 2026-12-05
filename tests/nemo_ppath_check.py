"""Chunk prompt path against the pass by pass path on the same prompt: logits after the prompt, and the first tokens.
usage: nemo_ppath_check.py MODEL.gguf [ids file]"""
import os, sys, time
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine  # noqa: E402

ids = [int(v) for v in Path(sys.argv[2] if len(sys.argv) > 2 else root / "logs" / "nemo_ids_edit.txt").read_text().strip().split(",")]
res = {}
for mode in ("0", "1"):
    os.environ["NEMO_PPATH"] = mode
    e = Engine(sys.argv[1], ctx=4096, device=1)
    e.feed(ids[:8]); e.reset()                      # warm up
    t0 = time.time(); e.feed(ids); dt = time.time() - t0
    lg = e.logits(); out = e.generate(40)
    res[mode] = (lg, out, dt); e.close()
    print(f"chunk path {'on' if mode == '1' else 'off'}: {len(ids)} tokens in {dt:.3f} s ({len(ids) / dt:.0f} tok/s), ctx {e.ctx}, first tokens {out[:10]}", flush=True)
a, b = res["0"][0], res["1"][0]
print(f"logits: largest difference {np.abs(a - b).max():.4g} of largest value {np.abs(a).max():.4g} (relative {np.abs(a - b).max() / np.abs(a).max():.3g}); top token {int(a.argmax())} and {int(b.argmax())}; "
      f"top two gap without chunks {np.sort(a)[-1] - np.sort(a)[-2]:.3g}")
k = 0
while k < 40 and res["0"][1][k] == res["1"][1][k]:
    k += 1
print(f"same first {k} of 40 generated tokens")
