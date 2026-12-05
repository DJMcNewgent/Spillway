"""Per-kernel time of one token in an nsys trace of q4_engine.exe.
usage: q4_prof.py logs\\q4prof_cuda_gpu_trace.csv [rows to print] [token index, default: second to last]"""
import csv
import re
import sys

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r.get("Name")]
starts = [i for i, r in enumerate(rows) if "k_embed_q8" in r["Name"]]
print(len(rows), "rows,", len(starts), "tokens")
k = int(sys.argv[3]) if len(sys.argv) > 3 else len(starts) - 2
seg = rows[starts[k]:starts[k + 1]]
agg = {}
for r in seg:
    m = re.match(r"(?:void )?(k_\w+(?:<\(int\)\d+>)?)", r["Name"])
    name = m.group(1) if m else r["Name"][:36]
    if "k_q4_mv" in name:
        name += f" grid {r['GrdX']} x {r['BlkX']}"
    name += " dev " + r.get("Device", "?")[-2:-1]
    a = agg.setdefault(name, [0, 0.0])
    a[0] += 1
    a[1] += float(r["Duration (ns)"])
tot = sum(a[1] for a in agg.values())
wall = float(seg[-1]["Start (ns)"]) + float(seg[-1]["Duration (ns)"]) - float(seg[0]["Start (ns)"])
print(f"token {k}: {len(seg)} GPU operations, busy {tot / 1e6:.2f} ms, wall {wall / 1e6:.2f} ms")
for name, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 24]:
    print(f"  {name:46s} n {c:4d}  avg {t / c / 1e3:7.1f} us  total {t / 1e3:7.0f} us  {100 * t / tot:5.1f}%")
