"""Per-kernel time inside burst passes, from an nsys cuda_gpu_trace csv. usage: prof_burst.py trace.csv [T ...]"""
import collections
import csv
import re
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r.get("Name")]
want = [int(x) for x in sys.argv[2:]] or [1, 8, 64]


def short(n):
    m = re.match(r"(?:void )?(k_\w+)(<[^(]*>)?", n)
    if not m:
        return n[:28]
    return m.group(1) + (m.group(2) or "")


# a burst starts at k_pf_embed (GrdY = T) and ends before the next k_pf_embed / after the last k_topk_stage
starts = [i for i, r in enumerate(rows) if "k_pf_embed" in r["Name"]]
for T in want:
    agg = collections.OrderedDict()
    nb = 0
    wall = 0.0
    for si, i in enumerate(starts):
        if int(rows[i]["GrdY"] or 0) != T:
            continue
        j = starts[si + 1] if si + 1 < len(starts) else len(rows)
        seg = [r for r in rows[i:j] if "k_" in r["Name"]]
        # cut at the last top-k stage of this burst
        last = max((k for k, r in enumerate(seg) if "k_topk" in r["Name"]), default=len(seg) - 1)
        seg = seg[:last + 1]
        nb += 1
        wall += float(seg[-1]["Start (ns)"]) + float(seg[-1]["Duration (ns)"]) - float(seg[0]["Start (ns)"])
        for r in seg:
            a = agg.setdefault(short(r["Name"]), [0, 0.0])
            a[0] += 1
            a[1] += float(r["Duration (ns)"])
    if not nb:
        continue
    tot = sum(a[1] for a in agg.values())
    print(f"--- T={T}: {nb} bursts, kernels {tot / nb / 1e6:.2f} ms, wall {wall / nb / 1e6:.2f} ms per burst")
    for k, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:22]:
        print(f"  {k:44s} n {c / nb:6.1f}  avg {t / c / 1e3:8.1f} us  total {t / nb / 1e3:8.1f} us")
