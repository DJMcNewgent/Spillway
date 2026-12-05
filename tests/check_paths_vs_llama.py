"""Which of our two paths is closer to llama.cpp? For many prompt lengths of one long text, compare the next-token
distribution of (a) the per-token path and (b) batched prefill with llama.cpp's top-10 probabilities.
llama-server runs on the other GPU (see compare_llama.py). usage: check_paths_vs_llama.py [model]"""
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare_llama as cl  # noqa: E402
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.engine import Engine  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402

MODEL = cl.MODEL
tok = Tokenizer(gguf_meta.read(MODEL, tensors=False))
src = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "server.py").read_text()
allids = tok.encode("Here is a Python module:\n\n" + src + "\n\n" + src)
NMAX = min(len(allids) - 1, 3400)
POS = sorted(set(list(range(100, NMAX, 50)) + [1990, 1999, 2000, 2001, 2002, 2003, 2999, 3000, 3001, 3002, 3003, 3004]))
POS = [p for p in POS if p <= NMAX]


def llama_ref():
    log = Path(__file__).with_name("llama_ref.log")
    cmd = [cl.SERVER, "-m", MODEL, "--device", cl.LDEV, "-ngl", "99", "-c", "8192", "--port", str(cl.PORT), "-np", "1", "--no-webui"]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        cl.wait_health(proc, log)
        out = {}
        for n in POS:
            r = cl.post("/completion", {"prompt": allids[:n], "n_predict": 1, "temperature": 0, "top_k": 1, "n_probs": 10,
                                        "return_tokens": True, "cache_prompt": True, "samplers": ["top_k"]})
            cp = r["completion_probabilities"][0]
            tops = cp.get("top_logprobs") or cp.get("top_probs") or []
            out[n] = [(t["id"], math.exp(t["logprob"]) if "logprob" in t else t["prob"]) for t in tops]
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except Exception:
            proc.kill()


def gap(p, ref):          # half the summed |difference| over llama.cpp's top tokens, plus the mass outside them
    d = sum(abs(float(p[t]) - q) for t, q in ref)
    rest_ref = max(0.0, 1.0 - sum(q for _, q in ref)); rest_p = max(0.0, 1.0 - sum(float(p[t]) for t, _ in ref))
    return 0.5 * (d + abs(rest_ref - rest_p))


t0 = time.time()
ref = llama_ref()
print(f"llama.cpp reference: {len(ref)} positions in {time.time() - t0:.0f} s", flush=True)
eng = Engine(MODEL, ctx=8192)
pt = {}
eng.set_batch(False); eng.reset(); prev = 0
for n in POS:
    eng.feed(allids[prev:n]); prev = n
    pt[n] = cl.softmax(eng.logits())
print(f"per-token pass done at {time.time() - t0:.0f} s", flush=True)
eng.set_batch(True)
rows = []
for n in POS:
    eng.reset(); eng.feed(allids[:n])
    pb = cl.softmax(eng.logits())
    r = ref[n]
    lt, lp = r[0]
    gp, gb = gap(pt[n], r), gap(pb, r)
    kl = float(np.sum(pt[n] * (np.log(pt[n] + 1e-30) - np.log(pb + 1e-30))))
    rows.append((n, lp, gp, gb, int(pt[n].argmax()) == lt, int(pb.argmax()) == lt, kl))
    flag = "  <-- paths disagree" if kl > 0.05 else ""
    if kl > 0.05 or max(gp, gb) > 0.1:      # detail: the text repeats, so the real next token is a ground truth of sorts
        real = allids[n]
        top3 = lambda p: " ".join(f"{int(t)}={p[t]:.2f}" for t in np.argsort(-p)[:3])
        print(f"       real next {real} {tok.decode([real])!r}: p llama {dict(r).get(real, 0.0):.3f}, per-token {pt[n][real]:.3f}, batched {pb[real]:.3f}"
              f" | llama top3 {' '.join(f'{t}={q:.2f}' for t, q in r[:3])} | per-token {top3(pt[n])} | batched {top3(pb)}", flush=True)
    print(f"{n:5d}: llama top {lt}={lp:.3f} | per-token gap {gp:.4f} top1 {'ok' if rows[-1][4] else 'NO'} | "
          f"batched gap {gb:.4f} top1 {'ok' if rows[-1][5] else 'NO'} | KL(pt||b) {kl:.1e}{flag}", flush=True)
a = np.array([(r[2], r[3]) for r in rows])
print(f"\nall {len(rows)} positions: mean gap per-token {a[:, 0].mean():.4f}, batched {a[:, 1].mean():.4f}; "
      f"max gap per-token {a[:, 0].max():.4f}, batched {a[:, 1].max():.4f}")
print(f"top-1 agreement with llama.cpp: per-token {sum(r[4] for r in rows)}/{len(rows)}, batched {sum(r[5] for r in rows)}/{len(rows)}")
conf = [r for r in rows if r[1] >= 0.9]; unsure = [r for r in rows if r[1] < 0.6]
for name, s in (("llama.cpp confident (top prob 0.9 or more)", conf), ("llama.cpp unsure (top prob under 0.6)", unsure)):
    if s:
        b = np.array([(r[2], r[3]) for r in s])
        print(f"{name}: {len(s)} positions, mean gap per-token {b[:, 0].mean():.4f}, batched {b[:, 1].mean():.4f}, "
              f"max {b[:, 0].max():.4f} / {b[:, 1].max():.4f}")
bad = [r for r in rows if r[6] > 0.05]
print(f"positions where our two paths disagree (KL over 0.05): {len(bad)}")
for r in bad:
    print(f"  {r[0]}: llama top prob {r[1]:.3f}, per-token gap {r[2]:.3f}, batched gap {r[3]:.3f} -> closer: {'per-token' if r[2] < r[3] else 'batched'}")
eng.close()
