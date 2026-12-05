"""Layer-split design for qwen4exp: layers [0, n0) live on the 4090, the rest on the 3090 Ti, each GPU keeps as many of
its own layers' experts as fit, and a missing expert is copied in from pinned RAM (about 0.12 ms, measured) into a
least-recently-used slot. Simulates that cache over the routing log and reports misses per token.
usage: q4_split.py [npz] [experts on 4090 = 7950] [experts on 3090 Ti = 8400]"""
import collections
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else r"logs\q4_use.npz"
cap = [int(sys.argv[2]) if len(sys.argv) > 2 else 7950, int(sys.argv[3]) if len(sys.argv) > 3 else 8400]
z = np.load(path)
sel = z["sel"].astype(np.int64)
T, NL, K = sel.shape
print(f"{T} tokens; capacity {cap[0]} experts on the 4090, {cap[1]} on the 3090 Ti, of {NL * 512}")


def run(n0, warm, cold_start):
    """LRU per GPU. warm = tokens used to pre-place by frequency (0 = none). Returns misses per token over the scored part."""
    caches = [collections.OrderedDict(), collections.OrderedDict()]
    start = 0
    if warm:
        c = np.zeros((NL, 512), np.int64)
        for row in sel[:warm]:
            np.add.at(c, (np.repeat(np.arange(NL), K), row.ravel()), 1)
        for g, (lo, hi) in enumerate(((0, n0), (n0, NL))):
            sub = c[lo:hi].ravel()
            order = np.argsort(-sub, kind="stable")[:cap[g]]
            for o in order[::-1]:                      # hottest most recently used
                caches[g][(lo + o // 512, o % 512)] = True
        start = warm
    miss = []
    for t in range(0 if cold_start else start, T):
        m = 0
        for il in range(NL):
            g = 0 if il < n0 else 1
            ca = caches[g]
            for e in sel[t, il]:
                key = (il, int(e))
                if key in ca:
                    ca.move_to_end(key)
                else:
                    m += 1
                    ca[key] = True
                    if len(ca) > cap[g]:
                        ca.popitem(last=False)
        if t >= start:
            miss.append(m)
    return np.array(miss)


h = T // 2
for n0 in (20, 24, 28):
    m = run(n0, h, False)
    print(f"4090 has layers 0..{n0 - 1}: pre-placed from the first {h} tokens, then LRU: misses per token mean {m.mean():.1f}, "
          f"median {np.median(m):.0f}, last quarter mean {m[-max(1, len(m) // 4):].mean():.1f}  ->  {m.mean() * 0.12:.2f} ms per token at 0.12 ms a miss")
m = run(24, 0, True)
q = max(1, T // 4)
print(f"no pre-placement, pure LRU from empty (24/24 split): misses per token by quarter: " + ", ".join(f"{m[i * q:(i + 1) * q].mean():.0f}" for i in range(4)))
