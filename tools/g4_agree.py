"""How far the native engine's greedy output and llama.cpp's agree on each benchmark prompt.
Reads logs/g4_native_out_<name>.txt and logs/g4_llama_out_<name>.txt."""
from pathlib import Path
logs = Path(__file__).resolve().parent.parent / "logs"
for name in ("chat", "code", "edit"):
    try:
        a = [int(x) for x in (logs / f"g4_native_out_{name}.txt").read_text().strip().split(",")]
        b = [int(x) for x in (logs / f"g4_llama_out_{name}.txt").read_text().strip().split(",")]
    except (OSError, ValueError) as e:
        print(name, "missing:", e); continue
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    common = len(set(a) & set(b)) / max(1, len(set(b)))
    print(f"{name}: native {len(a)} tokens, llama.cpp {len(b)}; identical for the first {i}; {100 * common:.0f}% of llama.cpp's distinct tokens also appear in the native output")
