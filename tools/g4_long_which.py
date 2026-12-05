"""For the long context test: how many records a target size is, and which record owns a given code.
usage: g4_long_which.py MODEL.gguf TARGET_TOKENS CODE"""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402
tok = Tokenizer(gguf_meta.read(sys.argv[1], tensors=False))
rng = random.Random(11)
cities = ["Lisbon", "Osaka", "Tulsa", "Bergen", "Cusco", "Perth", "Dakar", "Quito", "Riga", "Hanoi", "Turin", "Leeds"]
lines = [f"Record {i:05d}: the access code for the {cities[i % len(cities)]} depot is {rng.randrange(100000, 999999)}." for i in range(20000)]
per = len(tok.encode("\n".join(lines[:200]), add_bos=False)) / 200
n = int((int(sys.argv[2]) - 80) / per)
print("records:", n, "asked (middle):", n // 2, lines[n // 2])
hit = [i for i, l in enumerate(lines[:n]) if sys.argv[3] in l]
print("code", sys.argv[3], "belongs to record(s):", hit, [lines[i] for i in hit[:3]])
