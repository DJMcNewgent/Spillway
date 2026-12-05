"""Timing probe: how long do small chunks take through the prompt path at different depths (for wide draft checks)?
usage: g4_pf_small.py MODEL.gguf"""
import random, sys, time
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine  # noqa: E402

e = Engine(sys.argv[1])
rng = random.Random(3)
tok = lambda n: [rng.randrange(1000, 200000) for _ in range(n)]
depth = 0
for target in (1000, 24000, 56000):
    e.feed(tok(target - depth), logits=False); depth = target
    row = []
    for n in (4, 26, 33, 65, 129, 26, 33, 65, 129, 4):
        t = time.perf_counter(); e.feed(tok(n), logits=False); dt = time.perf_counter() - t; depth += n
        row.append(f"{n}: {dt * 1000:.1f} ms")
    print(f"depth {target}: " + ", ".join(row), flush=True)
e.close()
