"""8 bit against 16 bit inputs, measured token by token: llama.cpp's plain greedy output for the three benchmark
requests is fed back one token at a time (so both modes see exactly the same context at every step), and at every
step the engine's top choice is compared with llama.cpp's token. Also: how often the two modes agree with each other,
and how close the calls were where they do not. usage: nemo_bits_check.py MODEL.gguf"""
import os, sys
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine  # noqa: E402

names = ("chat", "code", "edit")
ids = {n: [int(v) for v in (root / "logs" / f"nemo_ids_{n}.txt").read_text().strip().split(",")] for n in names}
ref = {n: [int(v) for v in (root / "logs" / f"nemo_llama_out_{n}.txt").read_text().strip().split(",") if v.strip() not in ("", "None")] for n in names}
got = {}
for bits in ("16", "8"):
    os.environ["NEMO_XBITS"] = bits
    e = Engine(sys.argv[1], ctx=4096, device=1); e.set_spec(False); rows = []
    for n in names:
        e.reset(); e.feed(ids[n])
        for tok in ref[n]:
            v, i = e.topk(2)
            rows.append((n, tok, i[0], v[0] - v[1], i[1]))
            e.feed([tok])
    got[bits] = rows; e.close()
N = len(got["8"])
for bits in ("16", "8"):
    r = got[bits]; hit = sum(1 for x in r if x[2] == x[1]); second = sum(1 for x in r if x[2] != x[1] and x[4] == x[1])
    gaps = sorted(x[3] for x in r if x[2] != x[1])
    print(f"{bits} bit inputs: top choice equals llama.cpp's token at {hit} of {N} steps ({100.0 * hit / N:.1f}%); at {second} of the other {N - hit} llama.cpp's token is the second choice; "
          f"gap between first and second choice at those steps: median {gaps[len(gaps) // 2] if gaps else 0:.2f}, largest {gaps[-1] if gaps else 0:.2f}")
same = sum(1 for a, b in zip(got["8"], got["16"]) if a[2] == b[2])
dg = sorted(b[3] for a, b in zip(got["8"], got["16"]) if a[2] != b[2])
allg = sorted(b[3] for b in got["16"])
print(f"8 bit and 16 bit pick the same token at {same} of {N} steps ({100.0 * same / N:.1f}%); where they differ, the 16 bit gap between first and second choice is "
      f"median {dg[len(dg) // 2] if dg else 0:.2f}, largest {dg[-1] if dg else 0:.2f} (over all steps the median gap is {allg[len(allg) // 2]:.2f})")
