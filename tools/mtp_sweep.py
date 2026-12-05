"""Sweep MTP draft settings through tests/mtp_bench.py and print one summary line per setting.
usage: py tools\\mtp_sweep.py model.gguf "CMIN=0.1,GAIN=0.97" "CMIN=0.35" ...   (keys: K, CMIN, GAIN, BASE, KMIN)"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
model = sys.argv[1]
mode = "greedy"
for spec in sys.argv[2:]:
    if spec in ("greedy", "sampled", "both"):
        mode = spec
        continue
    env = dict(os.environ, SPW_MTP="1")
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        env["SPW_MTP_" + k] = v
    out = subprocess.run([sys.executable, "-u", str(ROOT / "tests" / "mtp_bench.py"), model, "1", "400", mode],
                         capture_output=True, text=True, env=env, cwd=str(ROOT)).stdout
    rows = []
    for ln in out.splitlines():
        m = re.match(r"(\S+(?: edit)?)\s+(greedy|sampled)\s+out\s+\d+\s+plain\s+([\d.]+).*copy\+mtp\s+([\d.]+) x([\d.]+)", ln)
        if m:
            rows.append(f"{m.group(1)}/{m.group(2)[0]} {m.group(4)} (x{m.group(5)})")
    tot = [ln for ln in out.splitlines() if ln.startswith("totals")]
    print(f"[{spec or 'default'}] " + "  ".join(rows) + "  ||  " + (tot[0] if tot else out[-300:]), flush=True)
