"""Print the metadata of every mmproj file under a folder next to the width of the models beside it."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header_kv

for f in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS"))).rglob("*mmproj*.gguf")):
    kv = read_header_kv(str(f))
    keep = {k: v for k, v in kv.items() if not isinstance(v, (list, dict)) and ("proj" in k or "embedding" in k
            or k in ("general.architecture", "general.name", "clip.projector_type", "general.type"))}
    print(f.parent.name, "/", f.name, "\n   ", keep)
    for g in sorted(f.parent.glob("*.gguf")):
        if "mmproj" in g.name.lower() or "-0000" in g.name and "-00001-" not in g.name:
            continue
        try:
            k2 = read_header_kv(str(g))
            a = k2.get("general.architecture")
            print("    beside:", g.name, "| arch", a, "| width", k2.get(f"{a}.embedding_length"))
        except Exception as e:
            print("    beside:", g.name, "unreadable", e)
