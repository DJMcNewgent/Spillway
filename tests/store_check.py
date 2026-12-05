"""Draft store check: does text written in an earlier request speed up a later one, and is the output unchanged?
Greedy decoding, thinking off. Baseline = store off. Then with the store: a first task (fills the store), a similar
task, the first task again in a fresh conversation, and an unrelated question (control)."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["SPILLWAY_CACHE"] = tempfile.mkdtemp(prefix="spw_store_")
from spillway.native.runtime import Model, Sampling, Stats  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
SYS = "You are a coding assistant. Reply with one complete Python file in a code block and nothing else."
T1 = "Write a script that reads sales.csv with columns date, region, units, price and prints total revenue per region, sorted high to low. Use argparse for the path and a main guard."
T2 = "Write a script that reads orders.csv with columns date, customer, quantity, unit_price and prints total spend per customer, sorted high to low. Use argparse for the path and a main guard."
C1 = "Explain how a heat pump heats a house in three short paragraphs."
TASKS = [("first task", SYS, T1), ("similar task", SYS, T2), ("first task again", SYS, T1), ("unrelated question", "You are a helpful assistant.", C1)]

m = Model(MODEL, ctx=8192)
e = m.engine
path = m.store_path


def run(sysmsg, user):
    st = Stats()
    before = (e.store_stats(), e.spec_stats())
    text = "".join(p for _, p in m.chat_stream([{"role": "system", "content": sysmsg}, {"role": "user", "content": user}],
                                               enable_thinking=False, max_tokens=N, sampling=Sampling(temperature=0.0), stats=st))
    a, b = e.store_stats(), e.spec_stats()
    d = {k: a[k] - before[0][k] for k in ("bursts", "drafted", "accepted")}
    cp = {k: b[k] - before[1][k] for k in b}
    return text, st, d, cp


base = {}
m.store_path = None
e.store_clear()
for name, s, u in TASKS:
    text, st, d, cp = run(s, u)
    if name == "first task again" and text != base["first task"][0]:
        print("   BUG: the same greedy request gave a different answer the second time (prompt reuse)", flush=True)
    base[name] = (text, st.decode_tps)
    print(f"store off  {name:20s} {st.gen_tokens:4d} tokens  {st.decode_tps:7.1f} tok/s", flush=True)
m.store_path = path
e.store_clear()
for name, s, u in TASKS:
    text, st, d, cp = run(s, u)
    bt, btps = base[name]
    same = text == bt
    print(f"store on   {name:20s} {st.gen_tokens:4d} tokens  {st.decode_tps:7.1f} tok/s  x{st.decode_tps / btps:.2f}  output {'identical' if same else 'DIFFERS'}"
          f"  store bursts {d['bursts']} drafted {d['drafted']} accepted {d['accepted']}  store size {e.store_stats()['tokens']}", flush=True)
    if not same:
        i = next((k for k in range(min(len(text), len(bt))) if text[k] != bt[k]), min(len(text), len(bt)))
        print(f"      first difference at char {i}: off {bt[i:i + 50]!r} / on {text[i:i + 50]!r}")
print("store file:", path, path.stat().st_size if path and path.exists() else 0, "bytes")
m.close()
