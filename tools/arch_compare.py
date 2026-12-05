"""Compare the structure of models against what the native engine supports today (qwen35moe).
Prints, per model: architecture keys that matter, tensor name patterns with counts, and bytes per tensor type."""
import collections, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header, FILE_TYPES, _split_parts
import os

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16"}
for path in sys.argv[1:]:
    kv, pat, by_type = None, collections.Counter(), collections.Counter()
    for fp in _split_parts(path):
        k, tens, start = read_header(fp)
        kv = kv or k
        order = sorted(tens, key=lambda t: t[3])
        ends = [t[3] for t in order[1:]] + [os.path.getsize(fp) - start]
        for (name, dims, ty, off), end in zip(order, ends):
            pat[re.sub(r"blk\.\d+\.", "blk.N.", name) + "  " + TYPES.get(ty, str(ty))] += 1
            by_type[TYPES.get(ty, str(ty))] += end - off
    a = kv.get("general.architecture")
    print("=" * 100, "\n", Path(path).name, "| arch", a)
    for key, v in kv.items():
        if key.startswith(a + ".") and not isinstance(v, dict):
            s = str(v)
            print("   ", key[len(a) + 1:], "=", s if len(s) < 90 else s[:90] + " ...")
    print("  bytes by type:", {t: f"{b / 2**30:.2f} GiB" for t, b in by_type.most_common()})
    print("  tensor patterns:")
    for p, n in sorted(pat.items()):
        print(f"     {n:4d}  {p}")
