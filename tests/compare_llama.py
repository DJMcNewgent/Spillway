"""Check the native engine against llama.cpp on the same GGUF.

llama-server runs on one GPU (default: the 3090 Ti, CUDA0 in llama.cpp's numbering) while the engine runs on the
other, so both stay loaded. For each prompt:
  * greedy continuation from both, compared token by token
  * teacher forced: llama.cpp's continuation is fed to the engine and at every step the engine's probability for
    llama.cpp's token and its own argmax are compared with llama.cpp's reported probabilities
"""
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.native.engine import Engine  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
SERVER = os.environ.get("LLAMA_SERVER", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    "llama.cpp-cuda", "llama-server.exe"))
LDEV = os.environ.get("LLAMA_DEVICE", "CUDA0")
PORT = 8093
N = 64

para = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable "
        "metal type, oil based ink and a wooden screw press into a system that could produce books far faster than "
        "scribes. Within fifty years presses operated in more than two hundred cities across Europe. ")
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n",
    "<|im_start|>user\nExplain why the sky is blue in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    para * 12 + "\nSummarize the passage above in one sentence:",
]


def post(path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(proc, log):
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited:\n" + Path(log).read_text(errors="replace")[-3000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server did not come up")


def llama_reference():
    log = Path(__file__).with_name("llama_ref.log")
    cmd = [SERVER, "-m", MODEL, "--device", LDEV, "-ngl", "99", "-c", "8192", "--port", str(PORT), "-np", "1",
           "--no-webui"]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        wait_health(proc, log)
        refs = []
        for p in PROMPTS:
            ids = post("/tokenize", {"content": p, "add_special": False, "parse_special": True})["tokens"]
            r = post("/completion", {"prompt": ids, "n_predict": N, "temperature": 0, "top_k": 1, "n_probs": 5,
                                     "return_tokens": True, "cache_prompt": False, "samplers": ["top_k"]})
            steps = []
            for cp in r.get("completion_probabilities", []):
                tops = cp.get("top_logprobs") or cp.get("top_probs") or []
                steps.append({"id": cp["id"], "top": [(t["id"], math.exp(t["logprob"]) if "logprob" in t else t["prob"])
                                                      for t in tops]})
            refs.append({"prompt": p, "ids": ids, "gen": r["tokens"], "steps": steps})
        return refs
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except Exception:
            proc.kill()


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def main():
    t0 = time.time()
    refs = llama_reference()
    print(f"llama.cpp reference done in {time.time() - t0:.0f} s")
    eng = Engine(MODEL, ctx=8192)
    print("engine:", eng.info)
    total_steps = agree = 0
    worst = 0.0
    all_ok = True
    for ref in refs:
        eng.reset()
        eng.feed(ref["ids"])
        ours = eng.generate(N, temperature=0.0)
        g = ref["gen"]
        same = 0
        while same < min(len(ours), len(g)) and ours[same] == g[same]:
            same += 1
        # teacher forced pass over llama.cpp's own continuation
        eng.reset()
        eng.feed(ref["ids"])
        dp = []
        for k, st in enumerate(ref["steps"]):
            p = softmax(eng.logits())
            amax = int(p.argmax())
            total_steps += 1
            agree += amax == st["id"]
            for tid, lp in st["top"][:3]:
                d = abs(float(p[tid]) - lp)
                dp.append(d)
                worst = max(worst, d)
            if k + 1 < len(ref["steps"]):
                eng.feed([st["id"]])
        head = ref["prompt"][:40].replace("\n", "\\n")
        ok = same == len(g)
        all_ok &= ok
        print(f"\nprompt '{head}...' ({len(ref['ids'])} tokens)")
        print(f"  greedy: {same}/{len(g)} tokens identical" + ("" if ok else f", first difference at {same}: ours {ours[same]} llama {g[same]}"))
        if not ok and same < len(ref["steps"]):
            print(f"  llama.cpp top probs at that step: {ref['steps'][same]['top'][:3]}")
        print(f"  teacher forced: mean |dp| over top-3 = {np.mean(dp):.4f}, max {np.max(dp):.4f}")
    print(f"\nargmax agreement (teacher forced): {agree}/{total_steps}; worst prob gap {worst:.4f}")
    print("RESULT", "MATCH" if all_ok else "DIFFERS (see above; small gaps at near ties are expected from float order)")
    eng.close()


if __name__ == "__main__":
    main()
