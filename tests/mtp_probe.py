"""MTP draft block probe: runs engine\\spillway_engine.exe --mtp K on real chat prompts and prints how often the block's
drafts match the model's own greedy continuation, by depth, and what a draft costs.
usage: py tests\\mtp_probe.py model.gguf [K] [tokens]"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.chat import ChatFormat  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402

MODEL = sys.argv[1]
K = sys.argv[2] if len(sys.argv) > 2 else "6"
N = sys.argv[3] if len(sys.argv) > 3 else "300"
PROMPTS = {
    "prose": "Explain how a refrigerator keeps food cold, in about 300 words.",
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three unit tests.",
    "reasoning": "A train leaves at 9:40 and arrives at 13:05, stopping twice for 12 minutes each. What was its average "
                 "moving speed if the route is 246 km? Show the steps.",
}
meta = gguf_meta.read(MODEL, tensors=False)
tok = Tokenizer(meta)
chat = ChatFormat(meta, tok)
env = dict(os.environ, SPW_MTP="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
for name, text in PROMPTS.items():
    ids = tok.encode(chat.render([{"role": "user", "content": text}], enable_thinking=False))
    cmd = [str(ROOT / "engine" / "spillway_engine.exe"), MODEL, "--ctx", "8192", "--device", "1", "--n", N, "--mtp", K,
           "--ids", ",".join(map(str, ids))]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
    print(f"== {name} ({len(ids)} prompt tokens)")
    keep = [ln for ln in out.splitlines() if ln.startswith(("mtp", "  depth", "  mean", "  margin", "open failed", "no MTP", "draft failed"))]
    print("\n".join(keep) if keep else out[-1500:])
