"""Idle gaps between GPU operations of one warm token in an nsys trace. usage: q4_gaps.py logs\\q4prof_cuda_gpu_trace.csv"""
import collections
import csv
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r.get("Name")]
st = [i for i, r in enumerate(rows) if "k_embed_q8" in r["Name"]]
seg = rows[st[-2]:st[-1]]
gaps = []
for a, b in zip(seg, seg[1:]):
    g = float(b["Start (ns)"]) - float(a["Start (ns)"]) - float(a["Duration (ns)"])
    gaps.append((g, a["Name"][:30], b["Name"][:30]))
tot = sum(g for g, _, _ in gaps)
print("gaps total %.2f ms, n %d, median %.2f us" % (tot / 1e6, len(gaps), sorted(g for g, _, _ in gaps)[len(gaps) // 2] / 1e3))
big = [x for x in gaps if x[0] > 5000]
print("gaps > 5 us:", len(big), "sum %.2f ms" % (sum(x[0] for x in big) / 1e6))
c = collections.Counter(); s = collections.Counter()
for g, a, b in big:
    c[(a, b)] += 1; s[(a, b)] += g
for k, v in s.most_common(8):
    print(" ", k, c[k], "avg %.1f us" % (v / c[k] / 1e3))
