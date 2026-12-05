"""Control for check_paths_vs_llama.py: how much does llama.cpp disagree with itself at the same positions when only
its numerics change (f32 KV cache without flash attention, or small batches)? If it does not, the gaps of our paths at
those positions are our error, not the model being unstable there. usage: check_llama_self.py"""
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare_llama as cl  # noqa: E402
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402

tok = Tokenizer(gguf_meta.read(cl.MODEL, tensors=False))
src = (Path(__file__).resolve().parent.parent / "spillway" / "native" / "server.py").read_text()
allids = tok.encode("Here is a Python module:\n\n" + src + "\n\n" + src)
POS = [100, 900, 1300, 1900, 1950, 2000, 2001, 2003, 2300, 2350, 2400, 2450, 2600, 2700, 2999, 3000, 3002, 3003, 3250, 3300]


def run(extra):
    log = Path(__file__).with_name("llama_ref.log")
    cmd = [cl.SERVER, "-m", cl.MODEL, "--device", cl.LDEV, "-ngl", "99", "-c", "8192", "--port", str(cl.PORT), "-np", "1", "--no-webui"] + extra
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        cl.wait_health(proc, log)
        out = {}
        for n in POS:
            r = cl.post("/completion", {"prompt": allids[:n], "n_predict": 1, "temperature": 0, "top_k": 1, "n_probs": 10,
                                        "return_tokens": True, "cache_prompt": True, "samplers": ["top_k"]})
            tops = r["completion_probabilities"][0].get("top_logprobs") or []
            out[n] = {t["id"]: math.exp(t["logprob"]) for t in tops}
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except Exception:
            proc.kill()
        time.sleep(3)


def gap(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


variants = [("default", []), ("f32 KV, no flash attention", ["-ctk", "f32", "-ctv", "f32", "-fa", "off"]), ("batch 64", ["-b", "64", "-ub", "64"])]
res = {}
for name, extra in variants:
    try:
        res[name] = run(extra)
        print(f"{name}: done", flush=True)
    except Exception as ex:
        print(f"{name}: FAILED {str(ex)[-400:]}", flush=True)
base = res["default"]
for n in POS:
    top = max(base[n].items(), key=lambda kv: kv[1])
    line = f"{n:5d}: default top {top[0]}={top[1]:.3f}"
    for name, _ in variants[1:]:
        if name in res:
            t2 = max(res[name][n].items(), key=lambda kv: kv[1])
            line += f" | {name}: top {t2[0]}={t2[1]:.3f} gap {gap(base[n], res[name][n]):.4f}"
    print(line, flush=True)
