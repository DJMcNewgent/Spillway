"""Final hidden state (after the output norm) of every prompt token from llama.cpp, saved for comparison.
usage: g4_llama_emb.py MODEL.gguf IDS OUT.npy [--device CUDA1]"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.llama import find_binary  # noqa: E402

model, ids, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
port = 8094
proc = subprocess.Popen([find_binary("llama-server"), "-m", model, "-c", "4096", "-ngl", os.environ.get("G4_NGL", "999"), "-dev", "CUDA1",
                         "--port", str(port), "--no-webui", "--no-mmproj", "--embeddings", "--pooling", "none"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            if proc.poll() is not None:
                sys.exit("llama-server refused the model (see tools/g4_load_err.py)")
            time.sleep(1)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/embedding", data=json.dumps({"content": ids, "embd_normalize": -1}).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    e = np.array(r[0]["embedding"] if isinstance(r, list) else r["embedding"], dtype=np.float32)
    np.save(out, e)
    print("shape", e.shape, "first row norm", float(np.linalg.norm(e.reshape(-1, e.shape[-1])[0])))
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
