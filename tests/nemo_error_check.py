"""An error on the card must come back as an error, not end the process: with the model loaded, a second copy is
opened on the same card (it cannot fit), then the first one is used again. usage: nemo_error_check.py MODEL.gguf"""
import os, sys
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native.engine import Engine, EngineError  # noqa: E402
seq = [int(v) for v in (root / "logs" / "nemo_seq.txt").read_text().split(",")]
a = Engine(sys.argv[1], ctx=4096, device=1)
a.feed(seq[:5]); first = a.generate(12)
try:
    b = Engine(sys.argv[1], ctx=4096, device=1)
    print("FAIL a second copy opened on a full card"); b.close()
except EngineError as ex:
    print("PASS the second open came back as an error:", str(ex)[:120])
a.reset(); a.feed(seq[:5]); again = a.generate(12)
print(("PASS" if again == first else "FAIL"), "the first engine still works after that:", again[:6])
try:
    a.feed([10 ** 9])
    print("FAIL a bad token id was accepted")
except EngineError as ex:
    print("PASS a bad token id is refused:", str(ex)[:80])
a.close(); print("done")
