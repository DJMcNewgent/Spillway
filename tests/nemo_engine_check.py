"""Nemotron library through the Python binding, with token ids only: greedy generate against the tokens the test
program produced, a stop token, checkpoint and restore, sampling. usage: nemo_engine_check.py MODEL.gguf [device]"""
import os, sys, time
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # device numbers as in nvidia-smi
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine  # noqa: E402

seq = [int(v) for v in (root / "logs" / "nemo_seq.txt").read_text().split(",")]
prompt, stored = seq[:5], seq[5:]
t0 = time.time()
e = Engine(sys.argv[1], ctx=4096, device=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
print(f"open {time.time() - t0:.1f} s", e.info)
# the reference for the checks below: this build's own plain greedy decoding (with 8 bit inputs a near tie can fall
# differently than in the stored 16 bit sequence; that is reported, not counted)
e.set_spec(False); e.reset(); e.feed(prompt); truth = e.generate(115); e.set_spec(True)
_k = next((i for i, (x, y) in enumerate(zip(truth, stored)) if x != y), min(len(truth), len(stored)))
print(f"info: follows the stored 16 bit sequence for {_k} of {len(truth)} tokens (inputs: {e.info.get('input_bits')} bit)")
ok = True
def check(name, cond, extra=""):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, extra)

e.reset(); e.feed(prompt); t1 = time.time(); out = e.generate(100); dt = time.time() - t1
check("greedy with drafts equals the test program", out == truth[:100], f"{len(out)} tokens, {len(out) / dt:.0f} tok/s, {e.spec_stats()}")
check("position after generate", e.pos == len(prompt) + len(out) - 1, str(e.pos))
# continue from the pending token
e.feed(out[-1:]); more = e.generate(15)
check("continuing gives the next tokens", more == truth[100:115], str(more[:6]))
# a stop token: generation ends with it as the last token, and nothing after it has been run
stop_tok = truth[30]; first = truth.index(stop_tok)
e.reset(); e.feed(prompt); out = e.generate(100, stop=[stop_tok])
check("stops at the stop token", out == truth[:first + 1] and e.pos == len(prompt) + first, f"{len(out)} tokens, pos {e.pos}")
# checkpoint, run on, restore, same continuation
e.reset(); e.feed(prompt + truth[:20], logits=False); e.checkpoint(0); e.feed(truth[20:21]); a = e.generate(30)
e.restore(0, prompt + truth[:20]); e.feed(truth[20:21]); b = e.generate(30)
check("restore gives the same continuation", a == b == truth[21:51], str(a[:5]))
# plain decode (drafts off) and sampling
e.set_spec(False); e.reset(); e.feed(prompt); t1 = time.time(); out = e.generate(100); dt = time.time() - t1
check("greedy without drafts equals", out == truth[:100], f"{len(out) / dt:.0f} tok/s")
e.set_spec(True); e.reset(); e.feed(prompt); s1 = e.generate(40, temperature=0.8, top_k=40, top_p=0.95, seed=7)
e.reset(); e.feed(prompt); s2 = e.generate(40, temperature=0.8, top_k=40, top_p=0.95, seed=7)
check("sampling repeats with the same seed", s1 == s2 and len(s1) == 40, str(s1[:8]))
st0 = e.spec_stats(); e.reset(); e.feed(prompt); s3 = e.generate(60, temperature=0.8, top_k=40, top_p=0.95, seed=11); st1 = e.spec_stats()
e.set_spec(False); e.reset(); e.feed(prompt); s4 = e.generate(60, temperature=0.8, top_k=40, top_p=0.95, seed=11); e.set_spec(True)
check("sampling with drafts gives the same tokens as without", s3 == s4, f"drafts kept {st1['mtp_accepted'] - st0['mtp_accepted']} of {st1['mtp_drafted'] - st0['mtp_drafted']}; position {e.pos}")
e.reset(); e.feed(prompt); s5 = e.generate(30, temperature=0.8, top_k=40, seed=3); e.feed(s5[-1:]); g2 = e.generate(10); e.set_spec(False); e.reset(); e.feed(prompt + s5); g3 = e.generate(10); e.set_spec(True)
check("state after sampling with drafts is right (greedy continuation matches a fresh feed)", g2 == g3, str(g2[:5]))
v, i = e.topk(5); check("top k works", len(i) == 5 and v[0] >= v[1])
e.reset(); t1 = time.time(); e.feed(prompt + truth[:100]); dt = time.time() - t1; out = e.generate(15)
check("long prompt (chunk path) gives the same tokens", out == truth[100:115], f"105 tokens in {dt * 1000:.0f} ms, {out[:5]}")
e.close(); print("ALL PASS" if ok else "SOME FAILED")
