"""The same prompt through llama.cpp, greedy, with the top probabilities of every step, to compare with q5_ref.py.
usage: q5_llama_ref.py MODEL.gguf [--prompt TEXT] [--n 6] [--device CUDA1]"""
import argparse, json, math, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.llama import find_binary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--n", type=int, default=6); ap.add_argument("--device", default="CUDA1")
a = ap.parse_args()
port = 8093
proc = subprocess.Popen([find_binary("llama-server"), "-m", a.model, "-c", "4096", "-ngl", "999", "-dev", a.device,
                         "--port", str(port), "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env=dict(__import__("os").environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            time.sleep(1)
    body = {"prompt": a.prompt, "n_predict": a.n, "temperature": 0, "top_k": 1, "n_probs": 5, "cache_prompt": False,
            "post_sampling_probs": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    for i, st in enumerate(r.get("completion_probabilities", [])):
        tops = st.get("top_logprobs") or st.get("top_probs") or st.get("probs") or []
        def pr(x):
            return math.exp(x["logprob"]) if "logprob" in x else x.get("prob", 0.0)
        print(f"step {i}: " + "  ".join(f"{(x.get('token') or x.get('tok_str'))!r} {pr(x):.3f}" for x in tops))
    print("text:", repr(r.get("content")))
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
