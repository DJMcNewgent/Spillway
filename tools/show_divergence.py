"""Where do the long answers of a `spillway check` run part? Prints the text around the first difference."""
import json, sys
from pathlib import Path

logs = Path(__file__).resolve().parent.parent / "profiles" / "logs"
for f in sorted(logs.glob("check_*.json")):
    if len(sys.argv) > 1 and sys.argv[1].lower() not in f.name.lower():
        continue
    r = json.loads(f.read_text(encoding="utf-8"))
    print("=====", f.name[6:-5])
    for i, (a, b) in enumerate(zip(r["answers_on"], r["answers_off"])):
        if a == b:
            continue
        n = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"  answer {i + 1}: same for {n} of {max(len(a), len(b))} characters")
        print(f"     ...{a[max(0, n - 60):n]!r}")
        print(f"     drafting on : {a[n:n + 70]!r}")
        print(f"     drafting off: {b[n:n + 70]!r}")
