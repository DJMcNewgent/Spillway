"""Burst decode check: output with copy drafts on vs off (greedy and sampled with a fixed seed), and the speed of each.
Where the two differ, prints the model's own probabilities at that position (a near-tie means either is a valid pick).
usage: python tests/spec_check.py model.gguf [gpu] [max_tokens]"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.native.runtime import Model, Stats  # noqa: E402

MODEL = sys.argv[1]
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 1
NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 900

CODE = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "planner.py").read_text(encoding="utf-8")
RECORDS = [{"id": i, "name": n, "city": c, "amount": a} for i, (n, c, a) in enumerate([
    ("Avery Stone", "Duluth", 1250.5), ("Jordan Pike", "St. Paul", 310.0), ("Riley Marsh", "Rochester", 87.25),
    ("Casey Holt", "Bloomington", 4410.0), ("Morgan Vale", "Mankato", 19.99), ("Quinn Baker", "Edina", 702.1),
    ("Devon Ash", "Winona", 55.0), ("Skyler Reed", "Bemidji", 963.4)], start=101)]
TASKS = {
    "code edit": "Here is a Python file.\n\n```python\n" + CODE + "\n```\n\nAdd a one-line docstring to every function "
                 "that has none, and change nothing else. Reply with the complete updated file in one code block.",
    "json transform": "Here is a JSON list:\n\n" + json.dumps(RECORDS, indent=2) + "\n\nReturn the same list with a new "
                      "field \"amount_rounded\" (amount rounded to a whole number) added to each record. JSON only.",
    "summary with quotes": "Here is a Python file.\n\n```python\n" + CODE + "\n```\n\nExplain what this file does in "
                           "about 250 words, quoting the three most important lines exactly.",
    "plain prose": "Explain how a refrigerator keeps food cold, in about 300 words.",
}
MODES = {"greedy": dict(temperature=0.0), "sampled": dict(temperature=0.7, top_k=20, top_p=0.8, seed=1234)}

m = Model(MODEL, ctx=16384, gpu=GPU)
print(m.engine.info)
e = m.engine
# warm the burst graphs so one-time setup is not counted
warm = m.tok.encode(m.chat.render([{"role": "user", "content": "Repeat this line 6 times: the quick brown fox jumps over the lazy dog near the old stone bridge."}], enable_thinking=False))
for kw in MODES.values():
    e.set_spec(True)
    m._prepare(warm, Stats())
    e.generate(160, stop=m.chat.stop_ids, **kw)
summary = []
for name, text in TASKS.items():
    ids = m.tok.encode(m.chat.render([{"role": "user", "content": text}], enable_thinking=False))
    for mode, kw in MODES.items():
        res = {}
        for spec in (0, 1):
            e.set_spec(bool(spec))
            m._prepare(ids, Stats())
            s0 = e.spec_stats()
            t0 = time.perf_counter()
            toks = e.generate(NMAX, stop=m.chat.stop_ids, **kw)
            dt = time.perf_counter() - t0
            s1 = e.spec_stats()
            res[spec] = (toks, len(toks) / dt, {k: s1[k] - s0[k] for k in s1})
        a, b = res[0][0], res[1][0]
        same = 0
        while same < min(len(a), len(b)) and a[same] == b[same]:
            same += 1
        st = res[1][2]
        acc = st["accepted"] / st["drafted"] if st["drafted"] else 0.0
        print(f"{name:20s} {mode:8s} prompt {len(ids):5d}  out {len(a):4d}/{len(b):4d}  plain {res[0][1]:6.1f} tok/s  burst "
              f"{res[1][1]:7.1f} tok/s  x{res[1][1] / res[0][1]:.2f}  identical {same}/{len(a)}  bursts {st['bursts']} "
              f"drafted {st['drafted']} accepted {st['accepted']} ({acc:.0%}) plain steps {st['plain_steps']}")
        summary.append((name, mode, res[0][1], res[1][1], same, len(a)))
        if same < min(len(a), len(b)):
            e.set_spec(False)
            m._prepare(ids, Stats())
            if same:
                e.feed(a[:same])
            v, i = e.topk(5)
            mx = max(v)
            p = [math.exp(x - mx) for x in v]
            z = sum(p)
            cand = ", ".join(f"{m.tok.decode([t])!r} {q / z:.1%}" for t, q in zip(i[:3], p[:3]))
            print(f"   differs at token {same}: plain {m.tok.decode(a[same:same + 6])!r} / burst {m.tok.decode(b[same:same + 6])!r}")
            print(f"   model's top picks there (temperature 1): {cand}")
m.close()
