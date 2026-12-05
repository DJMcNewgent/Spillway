"""Where the native engine libraries and their cache live, and how prebuilt engines are packed and installed.

Engines are looked for in, in this order: $SPILLWAY_ENGINES, the engine folder of a source checkout (where
engine\\*_build.bat puts them), and <Spillway data folder>/engines (where `spillway engines install` puts them,
so a pip installed Spillway can use engines it did not build).
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

from ..paths import ROOT as DATA

SRC = Path(__file__).resolve().parent.parent.parent          # source checkout root (site-packages when installed)
NAMES = ("spillway_engine", "spillway_g4", "spillway_nemo", "spillway_q4")


def file_name(base: str) -> str:
    return base + ".dll" if sys.platform == "win32" else "lib" + base + ".so"


def engine_dirs() -> list[Path]:
    env = os.environ.get("SPILLWAY_ENGINES")
    return [Path(d) for d in (env, SRC / "engine", DATA / "engines") if d]


def path(base: str) -> Path:
    """The library if it exists somewhere, else the place a source build would put it (for messages)."""
    for d in engine_dirs():
        p = d / file_name(base)
        if p.exists():
            return p
    return SRC / "engine" / file_name(base)


def all_libs() -> list[Path]:
    return [p for p in (path(n) for n in NAMES) if p.exists()]


def cache_dir() -> Path:
    d = Path(os.environ.get("SPILLWAY_CACHE") or DATA / "cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cuda_dll_dirs() -> list[str]:
    """Folders that hold the CUDA runtime (cudart, cuBLAS): a CUDA toolkit, or the llama.cpp CUDA build
    Spillway already uses, which ships the same libraries. Python does not search PATH for these."""
    dirs = [os.path.join(os.environ.get("CUDA_PATH", ""), "bin")]
    dirs += [d for d in os.environ.get("PATH", "").split(os.pathsep) if "cuda" in d.lower()]
    try:
        from ..llama import find_binary
        srv = find_binary("llama-server")
        if srv:
            dirs.append(str(Path(srv).parent))
    except Exception:
        pass
    return [d for d in dict.fromkeys(dirs) if d and os.path.isdir(d)]


# ------------------------------------------------------------------ pack / install
def pack(out: str) -> str:
    """Zip the engines built in this source folder, with a small manifest."""
    libs = all_libs()
    if not libs:
        raise RuntimeError("No engine libraries found. Build them first (engine\\build.bat, g4_build.bat, nemo_build.bat).")
    from .. import __version__
    info = {"spillway": __version__, "platform": sys.platform, "built": time.strftime("%Y-%m-%d"),
            "cuda": "12", "tested_gpus": "NVIDIA RTX 30 and 40 series",
            "files": {p.name: p.stat().st_size for p in libs}}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in libs:
            z.write(p, p.name)
        z.writestr("engines.json", json.dumps(info, indent=1))
    return f"{out}: {len(libs)} engines, {os.path.getsize(out) / 2 ** 20:.1f} MB"


def install(zip_path: str) -> str:
    """Unpack prebuilt engines into the Spillway data folder."""
    dest = DATA / "engines"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n == "engines.json" or (Path(n).name == n and Path(n).stem.replace("lib", "", 1) in NAMES)]
        if not any(n != "engines.json" for n in names):
            raise RuntimeError(f"{os.path.basename(zip_path)} holds no Spillway engine libraries.")
        info = json.loads(z.read("engines.json")) if "engines.json" in names else {}
        if info.get("platform") and info["platform"] != sys.platform:
            raise RuntimeError(f"These engines were built for {info['platform']}, this is {sys.platform}.")
        for n in names:
            z.extract(n, dest)
    return f"{len(names) - ('engines.json' in names)} engines installed in {dest}"


def status() -> str:
    L = []
    for n in NAMES:
        p = path(n)
        L.append(f"  {file_name(n):24} {'found: ' + str(p) if p.exists() else 'not found'}")
    return "Native engines:\n" + "\n".join(L)
