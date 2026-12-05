"""One-time migration: bring the native engine (Desktop\\FastModelFramework) into this Spillway folder under the
Spillway name. Copies only; the old folder is left untouched. Safe to run again (overwrites the copies)."""
import re
import shutil
import subprocess
from pathlib import Path

DST = Path(__file__).resolve().parent.parent
SRC = DST.parent / "FastModelFramework"
MODEL = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
OLD_MODEL = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\lmstudio-community\Qwen3.6-35B-A3B-GGUF\Qwen3.6-35B-A3B-Q4_K_M.gguf")


def code(s: str) -> str:
    s = s.replace("libfmf_engine", "libspillway_engine").replace("fmf_engine", "spillway_engine")
    s = s.replace("FMF_SPEC", "SPILLWAY_SPEC")
    s = s.replace("FMF_", "SPW_").replace("fmf_", "spw_")
    s = s.replace("native FMF engine", "native engine").replace("FMF native engine", "Spillway native engine")
    s = s.replace("Fast Model Framework", "Spillway").replace("FMF", "Spillway")
    return s


def py(s: str) -> str:
    s = code(s)
    s = s.replace("from fmf.", "from spillway.native.").replace("from fmf import", "from spillway.native import")
    s = s.replace('/ "fmf" /', '/ "spillway" / "native" /').replace('"-m", "fmf"', '"-m", "spillway"')
    s = s.replace('"owned_by": "fmf"', '"owned_by": "spillway"')
    s = s.replace(OLD_MODEL, MODEL)
    return s


def doc(s: str) -> str:
    s = re.sub(r"\bfmf serve\b", "spillway run", s)
    s = re.sub(r"\bfmf (plan|chat|generate|bench)\b", r"spillway \1", s)
    s = s.replace("`fmf/`", "`spillway/native/`").replace("`fmf/", "`spillway/native/").replace("(`fmf/", "(`spillway/native/")
    s = s.replace("Desktop\\FastModelFramework", "Desktop\\Spillway")
    s = s.replace("Burst FMF", "Burst").replace("Plain FMF", "Plain").replace("FMF native", "Native engine")
    return code(s)


def put(src: Path, dst: Path, fn=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fn is None:
        shutil.copy2(src, dst)
    else:
        dst.write_text(fn(src.read_text(encoding="utf-8")), encoding="utf-8", newline="")
    print("  ", dst.relative_to(DST))


# engine sources (binaries are rebuilt, profiler traces stay behind)
for name in ("prefill.inc", "burst.inc", "mkprobe.cu", "bwtest.cu", "build.bat", "build_exe.bat", "prof.bat"):
    put(SRC / "engine" / name, DST / "engine" / name, code)
put(SRC / "engine" / "fmf_engine.cu", DST / "engine" / "spillway_engine.cu", code)
for f in (SRC / "engine" / "backup_m3").iterdir():
    put(f, DST / "engine" / "backup_m3" / f.name)

# python front end -> spillway/native
for name in ("bench.py", "chat.py", "engine.py", "gguf_meta.py", "planner.py", "runtime.py", "server.py", "tokenizer.py", "cli.py"):
    put(SRC / "fmf" / name, DST / "spillway" / "native" / name, py)

# tests (scripts only), tools
for f in (SRC / "tests").glob("*.py"):
    put(f, DST / "tests" / f.name, py)
for f in (SRC / "tools").glob("patch_m4*.py"):
    put(f, DST / "tools" / "engine_patches_m4" / f.name)
put(SRC / "tools" / "prof_burst.py", DST / "tools" / "prof_burst.py")
put(SRC / "tok_case.txt", DST / "tests" / "tok_case.txt")

# docs
(DST / "docs").mkdir(exist_ok=True)
if not (DST / "docs" / "llama-backend.md").exists():
    shutil.copy2(DST / "README.md", DST / "docs" / "llama-backend.md")
put(SRC / "README.md", DST / "docs" / "native-engine.md", doc)

# reference material: llama.cpp source, early measurements
for d in ("llama.cpp-src", "phase0", "phase1"):
    r = subprocess.run(["robocopy", str(SRC / d), str(DST / "dev" / d), "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:1", "/W:1"])
    print("   dev/" + d, "robocopy exit", r.returncode)

# tidy: loose logs in the root go to logs/
(DST / "logs").mkdir(exist_ok=True)
for f in list(DST.glob("*.log")) + [DST / "bench_help.txt", DST / "server_help.txt"]:
    if f.exists():
        shutil.move(str(f), str(DST / "logs" / f.name))
print("done")
