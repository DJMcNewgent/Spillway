"""llama.cpp side of the Gemma 4 reference check: token ids of the prompt (with BOS) and the top probabilities of
every greedy step, as token ids. usage: g4_llama_ref.py MODEL.gguf [--prompt TEXT] [--n 6] [--device CUDA1]"""
import argparse, json, math, os, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.llama import find_binary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--prompt", default="The capital of France is")
ap.add_argument("--n", type=int, default=6); ap.add_argument("--device", default="CUDA1"); ap.add_argument("--ids"); ap.add_argument("--chat"); ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
port = 8093
proc = subprocess.Popen([find_binary("llama-server"), "-m", a.model, "-c", "4096", "-ngl", "999", "-dev", a.device,
                         "--port", str(port), "--no-webui", "--no-mmproj"], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            time.sleep(1)
    if a.chat:                                   # the model's own chat template around one user message
        text = post("/apply-template", {"messages": [{"role": "user", "content": a.chat}]})["prompt"]
        toks = post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
        if len(toks) > 1 and toks[0] == toks[1]:
            toks = toks[1:]
    else:
        toks = [int(x) for x in a.ids.split(",")] if a.ids else post("/tokenize", {"content": a.prompt, "add_special": True})["tokens"]
    print("ids:", ",".join(str(t) for t in toks))
    r = post("/completion", {"prompt": toks, "n_predict": a.n, "temperature": 0, "top_k": 1, "n_probs": 5,
                             "cache_prompt": False, "post_sampling_probs": False})
    for i, st in enumerate([] if a.quiet else r.get("completion_probabilities", [])):
        tops = st.get("top_logprobs") or st.get("top_probs") or []
        print(f"step {i}: " + "  ".join(f"{x.get('id')} {math.exp(x['logprob']) if 'logprob' in x else x.get('prob', 0):.3f}" for x in tops))
    print("text:", repr(r.get("content"))[:400])
    print("out:", ",".join(str(st.get("id")) for st in r.get("completion_probabilities", [])))
    tm = r.get("timings", {})
    print(f"llama.cpp plain: {tm.get('predicted_per_second', 0):.1f} tok/s over {tm.get('predicted_n', 0)} tokens")
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
