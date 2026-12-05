"""Where does `spillway plan` spend its time? Usage: py -3.13 tools\plan_profile.py MODEL"""
import sys, time, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
t0 = time.time()
from spillway.hardware import detect
from spillway.model import inspect
from spillway.llama import find_binary, capabilities, load_config
from spillway.planner import PlanOptions, plan
from spillway import spec as specmod
def lap(label):
    global t0
    print(f"{label:28s} {time.time() - t0:6.2f} s", flush=True); t0 = time.time()
lap("imports")
hw = detect(None); lap("hardware detect")
m = inspect(sys.argv[1]); lap("inspect (model header)")
server = find_binary("llama-server"); caps = capabilities(server); lap("llama.cpp capabilities")
p = plan(m, copy.deepcopy(hw), PlanOptions(), caps); lap("plan")
f = specmod.find_candidates(m, list(load_config().get("model_dirs", []))); lap("find drafters")
print({k: (v if isinstance(v, (str, type(None))) else [Path(d["path"]).name for d in v]) for k, v in f.items()})
