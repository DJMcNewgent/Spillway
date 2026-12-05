"""Per-kernel time of the last prefill chunk in an nsys cuda_gpu_trace csv. usage: prof_pf.py trace.csv"""
import collections
import csv
import re
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r.get("Name")]


def short(n):
    m = re.match(r"(?:void )?(k_\w+)(<[^(]*>)?", n)
    return (m.group(1) + (m.group(2) or "")) if m else n[:40]


starts = [i for i, r in enumerate(rows) if "k_pf_embed" in r["Name"]]
print("chunks:", len(starts), "rows:", len(rows))
i = starts[-1]
seg = rows[i:]
agg = collections.OrderedDict()
for r in seg:
    a = agg.setdefault(short(r["Name"]), [0, 0.0, 0])
    a[0] += 1
    a[1] += float(r["Duration (ns)"])
    a[2] = max(a[2], int(r.get("GrdX") or 0) * int(r.get("GrdY") or 1) * int(r.get("GrdZ") or 1))
tot = sum(a[1] for a in agg.values())
wall = float(seg[-1]["Start (ns)"]) + float(seg[-1]["Duration (ns)"]) - float(seg[0]["Start (ns)"])
print(f"kernels {tot / 1e6:.2f} ms, wall {wall / 1e6:.2f} ms")
for k, (c, t, g) in sorted(agg.items(), key=lambda x: -x[1][1])[:30]:
    print(f"  {k:46s} n {c:5d}  avg {t / c / 1e3:8.1f} us  total {t / 1e3:8.1f} us  {100 * t / tot:5.1f}%  maxgrid {g}")
