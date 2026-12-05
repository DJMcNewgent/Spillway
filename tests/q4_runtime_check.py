"""Qwen3.8 Flash Next through the spillway runtime (engine\\spillway_q4.dll): chat template, greedy and sampled generation,
copy drafts and the draft store. Loads 51 GiB of experts into locked RAM and uses both GPUs for about a minute.
usage: py tests\\q4_runtime_check.py [max_tokens]"""
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ["SPILLWAY_STORE"] = "0"                     # the test adds to the store by hand
from spillway.native.runtime import Model, Stats  # noqa: E402

path = sorted(glob.glob((__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M\*.gguf")))[0]
n_max = int(sys.argv[1]) if len(sys.argv) > 1 else 160
t0 = time.time()
m = Model(path)
print(f"loaded in {time.time() - t0:.1f} s, engine info {m.engine.info}", flush=True)
e = m.engine


def run(title, messages, spec, **kw):
    e.set_spec(spec)
    ids = m.tok.encode(m.chat.render(messages, enable_thinking=False))
    e.reset()
    a = time.perf_counter()
    e.feed(ids)
    b = time.perf_counter()
    s0 = e.spec_stats()
    toks = e.generate(n_max, stop=[t for t in (m.tok.id_of("<|im_end|>"), m.tok.id_of("<|endoftext|>")) if t is not None], **kw)
    c = time.perf_counter()
    s1 = e.spec_stats()
    text = m.tok.decode(toks)
    print(f"\n== {title}: prompt {len(ids)} tokens in {(b - a) * 1e3:.0f} ms ({len(ids) / (b - a):.0f} tok/s), "
          f"{len(toks)} tokens in {(c - b) * 1e3:.0f} ms ({len(toks) / (c - b):.1f} tok/s), "
          f"drafted {s1['drafted'] - s0['drafted']}, accepted {s1['accepted'] - s0['accepted']}, plain steps {s1['plain_steps'] - s0['plain_steps']}", flush=True)
    print(text[:420].replace("\n", " | "))
    return toks


q1 = [{"role": "user", "content": "Explain in a short paragraph why the sky is blue."}]
a = run("plain decode", q1, False)
b = run("same prompt, drafts on (nothing to copy yet)", q1, True)
print("\nidentical output with drafts on:", a == b)
code = "def area(w, h):\n    return w * h\n\ndef perimeter(w, h):\n    return 2 * (w + h)\n\ndef diagonal(w, h):\n    return (w * w + h * h) ** 0.5\n"
q2 = [{"role": "user", "content": "Repeat this Python file exactly, then add one function named volume(w, h, d):\n\n" + code}]
c = run("copy task, drafts off", q2, False)
d = run("copy task, drafts on", q2, True)
print("\nidentical output with drafts on:", c == d)
e.store_add(a)
f2 = run("first prompt again, answer now in the draft store", q1, True)
print("\nidentical output from the store:", a == f2, "store stats", e.store_stats())
g = run("sampled (temperature 0.7, seed 7), drafts off", q1, False, temperature=0.7, seed=7)
h = run("sampled (temperature 0.7, seed 7), drafts on", q1, True, temperature=0.7, seed=7)
print("\nidentical sampled output with drafts on:", g == h)
m.close()
