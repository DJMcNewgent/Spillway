"""Show why llama-server refuses a model: the error lines of a short load attempt. usage: g4_load_err.py MODEL.gguf"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.llama import find_binary  # noqa: E402

try:
    p = subprocess.run([find_binary("llama-server"), "-m", sys.argv[1], "-c", "512", "-ngl", "999", "-dev", "CUDA1", "--port", "8095",
                        "--no-webui"], capture_output=True, text=True, timeout=25, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
    out = p.stderr + p.stdout
except subprocess.TimeoutExpired as e:
    out = "(still running after 25 s, so it loaded)\n" + str((e.stderr or b"")[-600:])
lines = [l for l in out.splitlines() if "error" in l.lower() or "fail" in l.lower() or "expected" in l.lower()]
print("\n".join(l[:300] for l in lines[-8:]) or out[-600:])
