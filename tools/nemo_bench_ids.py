"""Token ids of Spillway's benchmark prompts under the model's chat template (thinking off), for the native engine,
and llama.cpp's own greedy continuation of each. Writes logs/nemo_ids_<name>.txt and logs/nemo_llama_out_<name>.txt.
usage: g4_bench_ids.py MODEL.gguf"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.llama import find_binary  # noqa: E402
from spillway.bench import PROMPTS  # noqa: E402

port = 8096
proc = subprocess.Popen([find_binary("llama-server"), "-m", sys.argv[1], "-c", "8192", "-ngl", "999", "-dev", "CUDA1", "--port", str(port),
                         "--no-webui", "--no-mmproj"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            if proc.poll() is not None:
                sys.exit("llama-server did not start")
            time.sleep(1)
    for name, prompt, n in PROMPTS:
        text = post("/apply-template", {"messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        toks = post("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
        if len(toks) > 1 and toks[0] == toks[1]:
            toks = toks[1:]
        (root / "logs" / f"nemo_ids_{name}.txt").write_text(",".join(map(str, toks)) + "\n", encoding="ascii")
        r = post("/completion", {"prompt": toks, "n_predict": n, "temperature": 0, "top_k": 1, "n_probs": 1, "cache_prompt": False})
        out = [st.get("id") for st in r.get("completion_probabilities", [])]
        (root / "logs" / f"nemo_llama_out_{name}.txt").write_text(",".join(map(str, out)) + "\n", encoding="ascii")
        tm = r.get("timings", {})
        print(f"{name}: prompt {len(toks)} tokens (ends {toks[-4:]}), llama.cpp plain greedy {tm.get('predicted_per_second', 0):.1f} tok/s over "
              f"{tm.get('predicted_n', 0)} tokens, stopped by {r.get('stop_type')}", flush=True)
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
