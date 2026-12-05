"""GEMM launches of the last prefill chunk grouped by grid shape. usage: prof_pf2.py trace.csv"""
import collections
import csv
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r.get("Name")]
print(list(rows[0].keys()))
starts = [i for i, r in enumerate(rows) if "k_pf_embed" in r["Name"]]
seg = rows[starts[-1]:]
agg = collections.OrderedDict()
for r in seg:
    if "k_gemm" not in r["Name"]:
        continue
    key = (r["Name"][:70], r.get("GrdX"), r.get("GrdY"), r.get("GrdZ"), r.get("BlkX"), r.get("DymSMem (MiB)"))
    a = agg.setdefault(key, [0, 0.0])
    a[0] += 1
    a[1] += float(r["Duration (ns)"])
for k, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print(f"  {str(k):120s} n {c:4d} avg {t / c / 1e3:8.1f} us total {t / 1e3:9.1f} us")
# first layer sequence
n = 0
for r in seg:
    if "k_" in r["Name"]:
        print(r["Name"][:60], r.get("GrdX"), r.get("GrdY"), r.get("GrdZ"), f'{float(r["Duration (ns)"]) / 1e3:.1f}')
        n += 1
        if n > 75:
            break
