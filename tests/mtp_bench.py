"""End-to-end speed of MTP drafts: the same generations with drafts off, copy drafts only, and copy + MTP drafts.
Reports tok/s, whether the output is identical to plain decode, and the draft statistics.
usage: set SPW_MTP=1, then  py tests\\mtp_bench.py model.gguf [gpu] [max_tokens] [greedy|sampled|both]"""
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SPW_MTP", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.native.runtime import Model, Stats  # noqa: E402

MODEL = sys.argv[1]
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 1
NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 400
WHICH = sys.argv[4] if len(sys.argv) > 4 else "both"

CODE = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "planner.py").read_text(encoding="utf-8")
TASKS = {
    "prose": "Explain how a refrigerator keeps food cold, in about 300 words.",
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three unit tests.",
    "reasoning": "A train leaves at 9:40 and arrives at 13:05, stopping twice for 12 minutes each. What was its average "
                 "moving speed if the route is 246 km? Show the steps.",
    "story": "Write a short story (about 250 words) about a lighthouse keeper who finds a message in a bottle.",
    "code edit": "Here is a Python file.\n\n```python\n" + CODE + "\n```\n\nAdd a one-line docstring to every function "
                 "that has none, and change nothing else. Reply with the complete updated file in one code block.",
}
MODES = {"greedy": dict(temperature=0.0), "sampled": dict(temperature=0.7, top_k=20, top_p=0.8, seed=1234)}
if WHICH != "both":
    MODES = {WHICH: MODES[WHICH]}
CONFIGS = [("plain", 0), ("copy", 1), ("copy+mtp", 3)]

m = Model(MODEL, ctx=16384, gpu=GPU)
e = m.engine
print(e.info, "mtp block loaded:", e.has_mtp, flush=True)
warm = m.tok.encode(m.chat.render([{"role": "user", "content": "Count from one to thirty in words, then repeat this line twice: the quick brown fox."}], enable_thinking=False))
for kw in MODES.values():          # one-time graph captures are not part of the measurement
    for _, mode in CONFIGS:
        e.set_spec(mode)
        m._prepare(warm, Stats())
        e.generate(200, stop=m.chat.stop_ids, **kw)
tot = {c: [0, 0.0] for c, _ in CONFIGS}
for name, text in TASKS.items():
    ids = m.tok.encode(m.chat.render([{"role": "user", "content": text}], enable_thinking=False))
    for mname, kw in MODES.items():
        res = {}
        for cname, mode in CONFIGS:
            e.set_spec(mode)
            m._prepare(ids, Stats())
            s0 = e.spec_stats()
            t0 = time.perf_counter()
            toks = e.generate(NMAX, stop=m.chat.stop_ids, **kw)
            dt = time.perf_counter() - t0
            s1 = e.spec_stats()
            res[cname] = (toks, len(toks) / dt, {k: s1[k] - s0[k] for k in s1})
            if name != "code edit":
                tot[cname][0] += len(toks); tot[cname][1] += dt
        a = res["plain"][0]
        line = f"{name:10s} {mname:8s} out {len(a):4d}  plain {res['plain'][1]:6.1f}"
        for cname in ("copy", "copy+mtp"):
            b = res[cname][0]
            same = 0
            while same < min(len(a), len(b)) and a[same] == b[same]:
                same += 1
            line += f" | {cname} {res[cname][1]:7.1f} x{res[cname][1] / res['plain'][1]:.2f} same {same}/{len(a)}"
        st = res["copy+mtp"][2]
        acc = st["mtp_accepted"] / st["mtp_drafted"] if st["mtp_drafted"] else 0.0
        line += (f" | mtp bursts {st['mtp_bursts']} drafted {st['mtp_drafted']} accepted {st['mtp_accepted']} ({acc:.0%})"
                 f" wasted steps {st['mtp_wasted']} plain steps {st['plain_steps']} copy bursts {st['bursts']}")
        print(line, flush=True)
print("totals without the code edit: " + "  ".join(f"{c} {v[0] / v[1]:.1f} tok/s" for c, v in tot.items() if v[1]), flush=True)
m.close()
