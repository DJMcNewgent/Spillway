"""Run `spillway plan` on every chat model found under the models folder and record time and outcome.
Usage: py -3.13 tools\plan_all.py [models_root]   (writes logs\plan_all.log and logs\plan_all.done)"""
import subprocess, sys, time, re
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS")))
here = Path(__file__).resolve().parent.parent
log = here / "logs" / "plan_all.log"
done = here / "logs" / "plan_all.done"
done.unlink(missing_ok=True)
skip = re.compile(r"(mmproj|mtp-|dflash-|vision|whisper|tts|embed|orpheus|Wan2|-0000[2-9]-of-)", re.I)
files = sorted(p for p in root.rglob("*.gguf") if not skip.search(p.name) and "snapshots" not in p.parts)
with log.open("w", encoding="utf-8") as out:
    for f in files:
        t = time.time()
        try:
            r = subprocess.run([sys.executable, "-m", "spillway", "plan", str(f)], cwd=here, capture_output=True,
                               text=True, timeout=240)
            body, code = (r.stdout + r.stderr).strip(), r.returncode
        except subprocess.TimeoutExpired:
            body, code = "TIMEOUT after 240 s", -1
        out.write(f"=== {f.name}  ({f.stat().st_size / 2**30:.1f} GiB)  exit {code}  {time.time() - t:.1f} s\n{body}\n\n")
        out.flush()
done.write_text("ok")
