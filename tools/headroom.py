"""How much room is there above llama.cpp for each model? The hard limit for one token is memory bandwidth:
a GPU cannot decode faster than (bytes it can read per second) / (bytes the model reads per token).
Prints that ceiling for the RTX 4090 next to the tensor types in the file (the native kernels cover few so far)."""
import collections, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import inspect, read_header, _split_parts

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
         14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
         23: "IQ4_XS", 30: "BF16"}
BW = 1008.0   # GB/s, RTX 4090
for path in sys.argv[1:]:
    m = inspect(path)
    by = collections.Counter()
    for fp in _split_parts(path):
        _, tens, start = read_header(fp)
        order = sorted(tens, key=lambda t: t[3])
        ends = [t[3] for t in order[1:]] + [os.path.getsize(fp) - start]
        for (name, dims, ty, off), end in zip(order, ends):
            by[TYPES.get(ty, str(ty))] += end - off
    gb = m.active_bytes / 1e9
    print(f"{Path(path).name}\n   arch {m.arch}, {'MoE %d of %d experts' % (m.n_expert_used, m.n_expert) if m.is_moe else 'dense'}, "
          f"file {m.total_bytes / 2**30:.1f} GiB, reads {gb:.2f} GB per token -> ceiling {BW / gb:.0f} tok/s on a 4090")
    print("   types:", ", ".join(f"{t} {b / 2**30:.1f}" for t, b in by.most_common() if b > 2**26))
