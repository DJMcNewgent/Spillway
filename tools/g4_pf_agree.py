"""Does chunked prompt processing (half precision) change what the engine writes? Compares the current outputs
(logs/g4_native_out_<name>.txt) with those of the exact token by token prompt path (logs/g4_exact_out_<name>.txt)."""
from pathlib import Path
logs = Path(__file__).resolve().parent.parent / "logs"
for name in ("chat", "code", "edit"):
    a = [int(x) for x in (logs / f"g4_native_out_{name}.txt").read_text().strip().split(",")]
    b = [int(x) for x in (logs / f"g4_exact_out_{name}.txt").read_text().strip().split(",")]
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    print(f"{name}: chunked {len(a)} tokens, exact {len(b)}; " + ("identical" if i == n and len(a) == len(b) else f"identical for the first {i}"))
