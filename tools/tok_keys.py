"""Tokenizer facts of a GGUF: keys, sizes, a few sample tokens. usage: tok_keys.py MODEL.gguf"""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header  # noqa: E402

kv, _, _ = read_header(sys.argv[1])
for k, v in kv.items():
    if k.startswith("tokenizer."):
        if isinstance(v, (list, tuple)):
            print(k, f"list[{len(v)}]", [x if not isinstance(x, str) else x[:14] for x in v[:8]], "...", [x if not isinstance(x, str) else x[:14] for x in v[236:246]])
        else:
            print(k, repr(v)[:160] if k != "tokenizer.chat_template" else f"(template, {len(v)} chars)")
tt = kv.get("tokenizer.ggml.token_type")
if tt:
    print("token types:", sorted(Counter(tt).items()))
toks = kv.get("tokenizer.ggml.tokens") or []
for i in (0, 1, 2, 3, 100, 101, 105, 106, 107, 108, 818, 5279, 45518, 236761):
    if i < len(toks):
        print(i, repr(toks[i]), tt[i] if tt else "")
