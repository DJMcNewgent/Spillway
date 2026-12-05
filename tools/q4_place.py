"""Expert placement study for qwen4exp from the routing log of q4_ref.py --feed (logs\\q4_use.npz).
Placement is chosen from the first part of the tokens and scored on the rest, so the score is not flattered.
usage: q4_place.py [npz] [experts that fit on the 4090 = 7600] [on the 3090 Ti = 10300]"""
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else r"logs\q4_use.npz"
cap0 = int(sys.argv[2]) if len(sys.argv) > 2 else 7600
cap1 = int(sys.argv[3]) if len(sys.argv) > 3 else 10300
z = np.load(path)
sel = z["sel"].astype(np.int64)            # [tokens, 48 layers, 10]
T, NL, K = sel.shape
print(f"{T} tokens, {T * NL * K} expert uses")
allc = np.zeros((NL, 512), np.int64)
np.add.at(allc, (np.repeat(np.arange(NL), K)[None, :].repeat(T, 0).ravel(), sel.reshape(T, -1).ravel()), 1)
s = np.sort(allc.ravel())[::-1]
cum = np.cumsum(s) / s.sum()
print(f"experts ever used: {(allc > 0).sum()} of {NL * 512}")
for frac in (0.05, 0.1, 0.2, 0.31, 0.5, 0.73):
    n = int(frac * NL * 512)
    print(f"  hottest {frac:4.0%} of experts ({n:5d}) carry {cum[n - 1]:.1%} of all uses (same tokens, optimistic)")


def score(train, test, cap0, cap1, label):
    c = np.zeros((NL, 512), np.int64)
    idx_l = np.repeat(np.arange(NL), K)
    for row in train:
        np.add.at(c, (idx_l, row.ravel()), 1)
    order = np.argsort(-c.ravel(), kind="stable")
    where = np.full(NL * 512, 2, np.int8)          # 0 = 4090, 1 = 3090 Ti, 2 = RAM
    where[order[:cap0]] = 0
    where[order[cap0:cap0 + cap1]] = 1
    w = where[(np.arange(NL)[None, :, None] * 512 + test)]      # [tokens, layers, 10]
    uses = [(w == d).mean() for d in (0, 1, 2)]
    local = (w == 0).all(axis=2)                                 # layer needs nothing off the 4090
    no_ram = (w < 2).all(axis=2)
    trips = (~local).sum(axis=1)                                 # round trips per token
    print(f"{label}: uses on 4090 {uses[0]:.1%}, 3090 Ti {uses[1]:.1%}, RAM {uses[2]:.1%} | layers fully on the 4090 {local.mean():.1%} | "
          f"layers needing RAM {1 - no_ram.mean():.1%} | off-4090 layers per token: mean {trips.mean():.1f} of {NL}")


h = T // 2
if h >= 5:
    score(sel[:h], sel[h:], cap0, cap1, f"placement from first {h} tokens, scored on the other {T - h}")
    score(sel[h:], sel[:h], cap0, cap1, "the reverse split")
    score(sel, sel, cap0, cap1, "placed and scored on all tokens (optimistic bound)")
    # how much would more 4090 room help
    for c0 in (4000, 7600, 10000, 12000):
        score(sel[:h], sel[h:], c0, cap1, f"  4090 holds {c0}")
