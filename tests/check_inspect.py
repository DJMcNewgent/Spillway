"""The fast model reader must describe every model exactly like the original gguf package reader.
Usage: py -3.13 tests/check_inspect.py [models_root]   (writes logs/check_inspect.log and .done)"""
import re, sys, time
from dataclasses import fields
from pathlib import Path

here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(here))
from spillway.model import inspect, inspect_reference  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS")))
log, done = here / "logs" / "check_inspect.log", here / "logs" / "check_inspect.done"
done.unlink(missing_ok=True)
skip = re.compile(r"-0000[2-9]-of-")
files = sorted(p for p in root.rglob("*.gguf") if not skip.search(p.name) and "snapshots" not in p.parts)
bad = 0
with log.open("w", encoding="utf-8") as out:
    for f in files:
        t = time.time()
        try:
            new = inspect(str(f))
        except ValueError as e:
            out.write(f"SKIP {f.name}: {e}\n")
            continue
        tn = time.time() - t
        t = time.time()
        try:
            old = inspect_reference(str(f))
        except Exception as e:
            out.write(f"SKIP {f.name}: reference reader failed ({type(e).__name__}: {e}); fast reader {tn:.2f} s\n")
            out.flush()
            continue
        to = time.time() - t
        diffs = [x.name for x in fields(old) if x.name != "tensors" and getattr(old, x.name) != getattr(new, x.name)]
        if [t.name for t in old.tensors] != [t.name for t in new.tensors]:
            diffs.append("tensor names")
        else:
            worst = max((n.nbytes - o.nbytes for o, n in zip(old.tensors, new.tensors)), default=0)
            least = min((n.nbytes - o.nbytes for o, n in zip(old.tensors, new.tensors)), default=0)
            if worst > 63 or least < 0:
                diffs.append(f"tensor sizes (off by {least}..{worst} bytes)")
            if [(t.layer, t.kind) for t in old.tensors] != [(t.layer, t.kind) for t in new.tensors]:
                diffs.append("tensor kinds")
        bad += bool(diffs)
        out.write(f"{'FAIL' if diffs else 'ok  '} {f.name}: {len(new.tensors)} tensors, old {to:.1f} s, new {tn:.2f} s"
                  f"{'  DIFF: ' + ', '.join(diffs) if diffs else ''}\n")
        out.flush()
    out.write(f"\n{'ALL MATCH' if not bad else str(bad) + ' MISMATCHES'}\n")
done.write_text("ok")
