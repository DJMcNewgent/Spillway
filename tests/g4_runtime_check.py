"""Gemma 4 through the native runtime (tokenizer, chat template, engine library, sampling, stop tokens).
Checks: a chat answer; drafts on against off, greedy and sampled (must be the same text); the three benchmark requests
with their times; a follow up turn that reuses the conversation so far.
usage: g4_runtime_check.py MODEL.gguf"""
import os, sys, time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
os.environ.setdefault("SPILLWAY_STORE", "0")
from spillway.native.runtime import Model, Sampling, Stats  # noqa: E402
from spillway.bench import PROMPTS  # noqa: E402

t0 = time.time()
m = Model(sys.argv[1])
print(f"loaded in {time.time() - t0:.1f} s: {m.engine.info}", flush=True)
print(f"draft head: {'yes' if m.engine.has_mtp else 'no'}; stop ids {m.chat.stop_ids}", flush=True)


def ask(messages, n, temp=0.0, seed=7, thinking=False):
    ids = m.tok.encode(m.chat.render(messages, enable_thinking=thinking))
    st = Stats()
    with m.lock:
        text = "".join(m.stream(ids, max_tokens=n, sampling=Sampling(temperature=temp, top_k=20, top_p=0.95, min_p=0.0, seed=seed), stats=st))
    return text, st


def line(st):
    return (f"prompt {st.prompt_tokens} tokens ({st.reused_tokens} reused) {st.prefill_s:.3f} s, {st.gen_tokens} tokens {st.decode_s:.3f} s "
            f"({st.decode_tps:.1f} tok/s), request {st.prefill_s + st.decode_s:.3f} s, finish {st.finish}")


ok = True
q = [{"role": "user", "content": "Why is the sky blue? Answer in three sentences."}]
text, st = ask(q, 160)
print("\n1. chat answer:", repr(text[:300]), "\n  ", line(st), flush=True)
ok &= st.finish == "stop" and len(text) > 40

for label, temp in (("greedy", 0.0), ("sampled, temperature 0.7, seed 7", 0.7)):
    res = {}
    for on in (True, False):
        m.engine.set_spec(on)
        m.engine.reset()
        a = m.engine.spec_stats()
        text, st = ask([{"role": "user", "content": PROMPTS[1][1]}], 200, temp=temp)
        b = m.engine.spec_stats()
        res[on] = (text, st, b["mtp_drafted"] - a["mtp_drafted"], b["mtp_accepted"] - a["mtp_accepted"])
    same = res[True][0] == res[False][0]
    ok &= same
    print(f"\n2. drafts on against off, {label}: {'same text' if same else 'DIFFERENT TEXT'}")
    print(f"   on : {line(res[True][1])}; drafted {res[True][2]}, kept {res[True][3]}")
    print(f"   off: {line(res[False][1])}", flush=True)
    if temp:
        print("   text:", repr(res[True][0][:160]))

m.engine.set_spec(True)
print("\n3. the benchmark requests (greedy, thinking off, drafts on)")
tot_t = tot_n = 0
for name, prompt, n in PROMPTS:
    m.engine.reset()
    text, st = ask([{"role": "user", "content": prompt}], n)
    tot_t += st.prefill_s + st.decode_s; tot_n += st.gen_tokens
    print(f"   {name}: {line(st)}", flush=True)
print(f"   all three: {tot_t:.2f} s for {tot_n} tokens, {tot_n / tot_t:.1f} tok/s of request time")

m.engine.reset()
conv = [{"role": "user", "content": "Name three primary colors."}]
a1, st1 = ask(conv, 80)
conv += [{"role": "assistant", "content": a1}, {"role": "user", "content": "Which of them is the color of grass when mixed with yellow?"}]
a2, st2 = ask(conv, 80)
print("\n4. follow up turn:", repr(a1[:80]), "->", repr(a2[:120]), "\n  ", line(st2))
ok &= st2.reused_tokens > 0
m.close()
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECK FAILED")
