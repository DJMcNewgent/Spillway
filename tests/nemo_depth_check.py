"""Nemotron library at depth: prompt speed and decode speed after prompts of growing length (the edit benchmark
prompt repeated). usage: nemo_depth_check.py MODEL.gguf [repeats, default 1,4,10,20]"""
import os, sys, time
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine  # noqa: E402

base = [int(v) for v in (root / "logs" / "nemo_ids_edit.txt").read_text().strip().split(",")]
reps = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1,4,10,20").split(",")]
e = Engine(sys.argv[1], ctx=0, device=1)
print(f"context {e.ctx}", flush=True)
e.feed(base[:80]); e.generate(8); e.reset()
for r in reps:
    ids = (base[:-8] * r + base[-8:])[: e.ctx - 200]
    e.reset(); t0 = time.time(); e.feed(ids); tp = time.time() - t0
    e.set_spec(False); t0 = time.time(); a = e.generate(48); td = time.time() - t0
    e.reset(); e.feed(ids); e.set_spec(True); t0 = time.time(); b = e.generate(96); ts = time.time() - t0
    print(f"{len(ids)} tokens: prompt {tp:.2f} s ({len(ids) / tp:.0f} tok/s); decode plain {len(a) / td:.0f} tok/s, with drafts {len(b) / ts:.0f} tok/s; same start {a[:40] == b[:40]}", flush=True)
e.close()
