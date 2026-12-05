"""Long contexts on the native Gemma 4 engine: a list of numbered records with random codes, then a question about one
record near the start, one in the middle and one near the end. Prints the context the engine chose, prompt speed,
decode speed and whether each answer is right. Sizes: about 8k, 24k tokens and close to the full context.
usage: g4_long_check.py MODEL.gguf [max tokens of the largest test]"""
import os, random, sys, time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
os.environ.setdefault("SPILLWAY_STORE", "0")
from spillway.native.runtime import Model, Sampling, Stats  # noqa: E402

t0 = time.time()
m = Model(sys.argv[1])
ctx = m.engine.ctx
print(f"loaded in {time.time() - t0:.1f} s; context chosen by the engine: {ctx} tokens; {m.engine.info}", flush=True)
rng = random.Random(11)
cities = ["Lisbon", "Osaka", "Tulsa", "Bergen", "Cusco", "Perth", "Dakar", "Quito", "Riga", "Hanoi", "Turin", "Leeds"]
lines = [f"Record {i:05d}: the access code for the {cities[i % len(cities)]} depot is {rng.randrange(100000, 999999)}." for i in range(20000)]
per = len(m.tok.encode("\n".join(lines[:200]), add_bos=False)) / 200
limit = int(sys.argv[2]) if len(sys.argv) > 2 else ctx - 700
ok = True
only = int(os.environ.get("G4_LONG_N", "0"))          # one question about the middle record of this many records
for target in ((0,) if only else (8000, 24000, limit)):
    if target > ctx - 600:
        target = ctx - 600
    if only:
        target = 10 ** 9
    n = only or int((target - 80) / per)
    doc = "\n".join(lines[:n])
    for which, idx in ((("middle", n // 2),) if only else (("start", 7), ("middle", n // 2), ("end", n - 9))):
        q = f"{doc}\n\nWhat is the access code in record {idx:05d}? Answer with the six digit number only."
        gen = os.environ.get("G4_LONG_GEN") == "1"
        if gen:
            q = f"{doc}\n\nList the access codes of records 00100 to 00112, one per line, as: record number, code."
        ids = m.tok.encode(m.chat.render([{"role": "user", "content": q}], enable_thinking=False))
        st = Stats()
        with m.lock:
            text = "".join(m.stream(ids, max_tokens=160 if gen else 24, sampling=Sampling(temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, seed=1), stats=st))
        want = lines[idx].rsplit(" ", 1)[1].rstrip(".")
        good = want in text if not gen else all(lines[i].rsplit(" ", 1)[1].rstrip(".") in text for i in range(100, 110))
        ok &= good
        fresh = st.prompt_tokens - st.reused_tokens
        print(f"{len(ids):6d} token prompt, record near the {which:6s}: {'right' if good else 'WRONG'} ({text.strip()[:30]!r}, wanted {want}); "
              f"{fresh} new prompt tokens in {st.prefill_s:.2f} s ({fresh / st.prefill_s:.0f} tok/s), decode {st.gen_tokens} tokens at {st.decode_tps:.0f} tok/s", flush=True)
    if target >= ctx - 600:
        break
m.close()
print("ALL RIGHT" if ok else "SOME ANSWER WRONG")
