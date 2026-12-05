"""Where Spillway keeps its own files (settings, profiles, caches, the downloaded llama.cpp).

Run from a source folder (this repository), that folder is used, as before. Installed with pip, the package sits in
site-packages, which is not a place for data, so a per user folder is used: %LOCALAPPDATA%\\Spillway on Windows,
~/Library/Application Support/Spillway on macOS, $XDG_DATA_HOME/spillway or ~/.local/share/spillway elsewhere.
SPILLWAY_HOME overrides both."""
from __future__ import annotations

import os
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent          # the folder that holds the spillway package


def home() -> Path:
    env = os.environ.get("SPILLWAY_HOME")
    if env:
        p = Path(env).expanduser()
    elif (SOURCE / "spillway.py").exists() or (SOURCE / "pyproject.toml").exists():
        return SOURCE                                    # a source checkout (also `pip install -e .`)
    elif sys.platform == "win32":
        p = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Spillway"
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "Spillway"
    else:
        p = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "spillway"
    p.mkdir(parents=True, exist_ok=True)
    return p


ROOT = home()
