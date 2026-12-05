"""Print saved profiles whose text mentions a word, compactly. usage: show_profile.py WORD"""
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent / "profiles"
for f in sorted(root.glob("*.json")):
    if f.name.startswith("gguf_index") or f.name.startswith(("hardware", "draft_lookup")):
        continue
    t = f.read_text(encoding="utf-8", errors="replace")
    if sys.argv[1].lower() not in t.lower():
        continue
    j = json.loads(t)
    print("==", f.name, list(j.keys()))
    for k, v in j.items():
        s = json.dumps(v)
        print("  ", k, ":", s if len(s) < 700 else s[:700] + " ...")
