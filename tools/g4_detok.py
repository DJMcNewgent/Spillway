"""Turn the native engine's output ids back into text with llama.cpp's tokenizer, to read what it wrote.
usage: g4_detok.py MODEL.gguf [name ...]   (reads logs/g4_native_out_<name>.txt, writes logs/g4_native_text_<name>.txt)"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.llama import find_binary  # noqa: E402

port = 8097
# the tokenizer only: no layers on a GPU
proc = subprocess.Popen([find_binary("llama-server"), "-m", sys.argv[1], "-c", "256", "-ngl", "0", "--port", str(port), "--no-webui", "--no-mmproj"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            if proc.poll() is not None:
                sys.exit("llama-server did not start")
            time.sleep(1)
    for name in sys.argv[2:] or ["chat", "code", "edit"]:
        ids = [int(x) for x in (root / "logs" / f"g4_native_out_{name}.txt").read_text().strip().split(",")]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/detokenize", data=json.dumps({"tokens": ids}).encode(), headers={"Content-Type": "application/json"})
        text = json.loads(urllib.request.urlopen(req, timeout=60).read())["content"]
        (root / "logs" / f"g4_native_text_{name}.txt").write_text(text, encoding="utf-8")
        print(f"== {name} ({len(ids)} tokens)\n{text[:420]!r}\n", flush=True)
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
