"""The three benchmark requests through the native Nemotron engine (runtime: tokenizer, chat template, prompt, decode
with the drafter), greedy, thinking off. Checks the prompt ids against llama.cpp's (logs/nemo_ids_*.txt from
tools/nemo_bench_ids.py) and the generated tokens against llama.cpp's greedy output.
usage: nemo_native_requests.py MODEL.gguf [gpu]      env: NEMO_XBITS=8|16, SPW_NEMO_PMIN, SPILLWAY_SPEC=0 for no drafts"""
import dataclasses, os, sys, time
from pathlib import Path
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.bench import PROMPTS  # noqa: E402
from spillway.native.runtime import Model, Stats  # noqa: E402

m = Model(sys.argv[1], ctx=8192, gpu=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
print(f"loaded in {m.load_s:.1f} s: {m.engine.info}", flush=True)
greedy = dataclasses.replace(m.defaults, temperature=0.0)

def ask(prompt, n):
    text = m.chat.render([{"role": "user", "content": prompt}], enable_thinking=False)
    ids = m.tok.encode(text)
    st = Stats(); t0 = time.perf_counter()
    with m.lock:
        out = "".join(m.stream(ids, max_tokens=n, sampling=greedy, stats=st))
    return ids, st, time.perf_counter() - t0, out

ask("Say hello in five words.", 24)
tot = 0.0
for name, prompt, n in PROMPTS:
    s0 = m.engine.spec_stats()
    ids, st, wall, out = ask(prompt, n)
    s1 = m.engine.spec_stats(); dr, ac = s1["mtp_drafted"] - s0["mtp_drafted"], s1["mtp_accepted"] - s0["mtp_accepted"]
    made = m.engine.tokens[len(ids):]
    note = ""
    f = root / "logs" / f"nemo_ids_{name}.txt"
    if f.exists():
        ref = [int(v) for v in f.read_text().strip().split(",")]
        note += " | prompt ids " + ("same as llama.cpp" if ref == ids else f"DIFFER from llama.cpp ({len(ids)} against {len(ref)}, first difference at {next((i for i, (x, y) in enumerate(zip(ids, ref)) if x != y), min(len(ids), len(ref)))})")
    f = root / "logs" / f"nemo_llama_out_{name}.txt"
    if f.exists():
        ref = [int(v) for v in f.read_text().strip().split(",") if v.strip() not in ("", "None")]
        k = 0
        while k < min(len(made), len(ref)) and made[k] == ref[k]:
            k += 1
        note += f" | same tokens as llama.cpp plain greedy for the first {k} of {min(len(made), len(ref))}"
    tot += st.prefill_s + st.decode_s
    print(f"{name}: prompt {len(ids)} tokens {st.prefill_s:.3f} s, decode {st.gen_tokens} tokens {st.decode_s:.3f} s ({st.gen_tokens / max(st.decode_s, 1e-9):.1f} tok/s), "
          f"request {st.prefill_s + st.decode_s:.3f} s, drafts kept {ac}/{dr}{note}", flush=True)
print(f"three requests: {tot:.3f} s", flush=True)
m.close()
