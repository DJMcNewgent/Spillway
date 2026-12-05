"""Print what the drafter search finds for a model, compactly. usage: show_candidates.py MODEL.gguf"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway import model as M, spec  # noqa: E402
info = M.inspect(sys.argv[1])
found = spec.find_candidates(info)
print(json.dumps(found, default=str)[:1500])
