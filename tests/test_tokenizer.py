"""Compare the native tokenizer with llama.cpp's on a spread of strings (needs llama-tokenize from Spillway's llama.cpp)."""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
EXE = os.environ.get("LLAMA_TOKENIZE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                   "llama.cpp-cuda", "llama-tokenize.exe"))
CASES = [
    "Hello world", "The capital of France is", "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1)+fibonacci(n-2)\n",
    "  leading spaces and\ttabs\n\n\nnewlines", "Numbers 1234567 and 3.14159, dates 2026-11-17!",
    "Unicode: café, naïve, 日本語のテキスト, emoji 🚀🔥, Ελληνικά, русский", "I'm sure it's they'll WE'VE",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n", "a" * 50 + " " + "xyz" * 20,
    "Mixed\r\nline\rendings  \n  ", "URL https://example.com/a?b=c&d=e#frag and email a.b@c.de",
]
t = Tokenizer(gguf_meta.read(MODEL, tensors=False))
ok = 0
for s in CASES:
    p = Path("tok_case.txt"); p.write_text(s, encoding="utf-8", newline="")
    out = subprocess.run([EXE, "-m", MODEL, "-f", str(p), "--ids", "--log-disable", "--no-bos"], capture_output=True, text=True)
    line = [l for l in out.stdout.strip().splitlines() if l.startswith("[")]
    ref = json.loads(line[-1]) if line else None
    got = t.encode(s)
    same = ref == got
    ok += same
    print(("OK   " if same else "DIFF ") + repr(s[:50]) + ("" if same else f"\n   ours {got}\n   ref  {ref}"))
    assert t.decode(got) == s or not same, "round trip failed"
print(f"{ok}/{len(CASES)} identical")
