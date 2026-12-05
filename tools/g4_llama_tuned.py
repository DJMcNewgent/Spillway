"""llama.cpp on Spillway's benchmark prompts, greedy, with the settings Spillway tuned for this model and two variants
(no drafting; MTP head with 4 drafts). The numbers the native engine has to beat on the same requests.
usage: g4_llama_tuned.py PROFILE.json"""
import copy, json, sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway import bench  # noqa: E402
from spillway.cli import _caps  # noqa: E402

prof = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
server, caps = _caps(required=True)
base = prof["settings"]
runs = [("tuned: " + prof["label"], base)]
plain = copy.deepcopy(base); plain["spec"] = None
runs.append(("no drafting", plain))
if base.get("spec"):
    for nm, types in ((4, base["spec"]["types"]), (2, ["draft-mtp"]), (3, ["draft-mtp"])):
        v = copy.deepcopy(base); v["spec"]["n_max"] = nm; v["spec"]["types"] = types
        runs.append((f"{'+'.join(types)} n={nm}", v))
for label, st in runs:
    try:
        r = bench.run(server, st, prof["model"], caps, label="g4cmp", greedy=True)
        print(f"{label}: {r.get('per_prompt')}  overall {r.get('tg')}  drafts kept {r.get('draft_accept')}", flush=True)
    except Exception as e:
        print(f"{label}: failed: {str(e)[:200]}", flush=True)
