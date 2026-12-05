"""New attention kernels against the old one (NEMO_ATTN=0): logits after short and longer prompts, first tokens.
usage: nemo_attn_check.py MODEL.gguf"""
import os, sys
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine  # noqa: E402
seq = [int(v) for v in (root / "logs" / "nemo_seq.txt").read_text().split(",")]
res = {}
for mode in ("0", "1"):
    os.environ["NEMO_ATTN"] = mode
    e = Engine(sys.argv[1], ctx=4096, device=1); e.set_spec(False); r = []
    for n in (1, 2, 3, 5, 8, 9, 17, 40):
        e.reset(); e.feed(seq[:n]); r.append((n, e.logits().copy()))
    e.reset(); e.feed(seq[:5]); r.append(("gen", e.generate(30)))
    res[mode] = r; e.close()
for (n, a), (_, b) in zip(res["0"], res["1"]):
    if n == "gen":
        k = 0
        while k < 30 and a[k] == b[k]: k += 1
        print(f"generate after 5 tokens: same first {k} of 30; old {a[:8]} new {b[:8]}")
    else:
        print(f"after {n} tokens: logits differ by {np.abs(a - b).max() / np.abs(a).max():.3g} of the largest; top {int(a.argmax())} and {int(b.argmax())}")
