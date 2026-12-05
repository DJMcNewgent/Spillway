"""Find llama.cpp binaries, detect their flag syntax, render a plan into argv, fetch releases."""
from __future__ import annotations

import io
import json
import os
import platform
import re
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from .paths import ROOT
CONFIG = ROOT / "spillway.json"
EXE = ".exe" if platform.system() == "Windows" else ""
CAPS_VERSION = 4          # bump when parse_caps learns a new flag, so cached capabilities refresh


def load_config() -> dict:
    if CONFIG.exists():
        try:
            return json.loads(CONFIG.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def save_config(cfg: dict) -> None:
    CONFIG.write_text(json.dumps(cfg, indent=2))


def find_binary(name: str) -> str | None:
    """Look in: config, $SPILLWAY_LLAMA_DIR, ./llama.cpp, PATH, common build folders."""
    cfg = load_config()
    ld = cfg.get("llama_dir")
    if ld and not Path(ld).is_absolute():
        ld = str(ROOT / ld)
    dirs = [ld, os.environ.get("SPILLWAY_LLAMA_DIR"), str(ROOT / "llama.cpp")]
    home = Path.home()
    dirs += [str(home / p) for p in ("llama.cpp/build/bin/Release", "llama.cpp/build/bin", "llama.cpp",
                                     "Tools/llama.cpp", "bin")]
    for d in filter(None, dirs):
        p = Path(d)
        for cand in [p / f"{name}{EXE}", *p.glob(f"*/{name}{EXE}")]:
            if cand.is_file():
                return str(cand)
    return shutil.which(name)


def _help_text(binary: str) -> str:
    try:
        r = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        return (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _list_devices(binary: str) -> list[dict]:
    """Parse `llama-server --list-devices`, e.g. `  CUDA0: NVIDIA GeForce RTX 4090 (24563 MiB, 23036 MiB free)`."""
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    try:
        r = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, timeout=60, env=env,
                           encoding="utf-8", errors="replace")
        out = (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return []
    devs = []
    for m in re.finditer(r"^\s*([A-Za-z]+\d+):\s*(.+?)\s*\((\d+) MiB,\s*(\d+) MiB free\)", out, re.M):
        devs.append({"name": m.group(1), "desc": m.group(2), "total_mb": int(m.group(3)),
                     "free_mb": int(m.group(4))})
    return devs


def parse_caps(txt: str) -> dict:
    spec_types = set()
    m = re.search(r"--spec-type\s+([\w,\-]+)", txt)
    if m:
        spec_types = set(m.group(1).split(","))
    kv_types = set()
    m = re.search(r"--cache-type-k TYPE\s+.*?allowed values:\s*(.+?)\(default", txt, re.S)
    if m:
        kv_types = {x.strip() for x in m.group(1).replace("\n", " ").split(",") if x.strip()}
    sm = re.search(r"--split-mode \{([^}]+)\}", txt)
    legacy_removed = bool(re.search(r"--draft-max N\s+the argument has been removed", txt))
    return {
        "help_ok": bool(txt),
        "fa_value": "[on|off|auto]" in txt or bool(re.search(r"--flash-attn\s+\[?on", txt)),
        "fit": "--fit [on|off]" in txt,
        "moe_cache": "--moe-cache-mib" in txt,
        "moe_cache_cpu_share": "--moe-cache-cpu-share" in txt,
        "n_cpu_moe": "--n-cpu-moe" in txt,
        "override_tensor": "--override-tensor" in txt,
        "load_mode": "--load-mode" in txt,
        "no_mmap": "--no-mmap" in txt,
        "lazy_mode": "--lazy-mode" in txt,
        "spec_types": sorted(spec_types),
        "spec_new_flags": "--spec-draft-n-max" in txt,
        "legacy_draft_flags": ("--draft-max" in txt) and not legacy_removed,
        "kv_types": sorted(kv_types) or ["f16", "q8_0", "q4_0"],
        "split_modes": [x.strip() for x in sm.group(1).split(",")] if sm else ["none", "layer", "row"],
        "prio": "--prio N" in txt,
        "poll": "--poll" in txt,
        "cache_ram": "--cache-ram" in txt,
        "parallel": "--parallel N" in txt,
        "device": "--device <dev1" in txt,
        "device_draft": "--device-draft" in txt,
        "no_webui": "--no-webui" in txt,
        "spec_draft_ubatch": "--spec-draft-n-ubatch" in txt,
        "mmproj_device": "--mmproj-device" in txt,
        "cpu_mask": "--cpu-mask" in txt and "--cpu-strict" in txt,
    }


def capabilities(binary: str, refresh: bool = False) -> dict:
    """Learn what this llama.cpp build supports from its own --help (cached per binary + mtime)."""
    cfg = load_config()
    key = f"v{CAPS_VERSION}|{binary}|{os.path.getmtime(binary) if os.path.exists(binary) else 0}"
    if not refresh and cfg.get("caps", {}).get("key") == key:
        return cfg["caps"]["value"]
    caps = parse_caps(_help_text(binary))
    caps["devices"] = _list_devices(binary)
    caps["binary"] = binary
    cfg["caps"] = {"key": key, "value": caps}
    save_config(cfg)
    return caps


def default_caps() -> dict:
    """Assumed capabilities when no llama.cpp binary is available (modern build)."""
    return {"help_ok": False, "fa_value": True, "fit": True, "moe_cache": True, "moe_cache_cpu_share": True,
            "n_cpu_moe": True, "override_tensor": True, "load_mode": True, "no_mmap": False, "lazy_mode": True,
            "spec_types": ["draft-simple", "draft-mtp", "ngram-mod"], "spec_new_flags": True,
            "legacy_draft_flags": False, "kv_types": ["f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_0"],
            "split_modes": ["none", "layer", "row", "tensor"], "prio": True, "poll": True, "cache_ram": True,
            "parallel": True, "device": True, "device_draft": True, "no_webui": False, "devices": [],
            "spec_draft_ubatch": True}


def render_args(settings: dict, model_path: str, caps: dict | None = None) -> list[str]:
    """Turn a settings dict into llama-server argv, using only flags this build understands."""
    caps = caps or default_caps()
    s = settings
    native = bool(s.get("native_fit"))
    a = ["-m", model_path, "-c", str(s["ctx"])]
    if native:
        a += ["-fit", "on"]             # baseline candidate: llama.cpp's own placement
    else:
        a += ["-ngl", str(s["ngl"])]
        if caps.get("fit"):
            a += ["-fit", "off"]        # our placement is explicit; don't let llama.cpp rearrange it
    a += ["-t", str(s["threads"]), "-tb", str(s["threads_batch"]), "-b", str(s["batch"]), "-ub", str(s["ubatch"])]
    a += ["-fa", "on"] if caps.get("fa_value", True) else ["-fa"]
    if s.get("ctk") and s["ctk"] != "f16":
        a += ["-ctk", s["ctk"], "-ctv", s["ctv"]]
    if s.get("devices") and caps.get("device"):
        a += ["-dev", ",".join(s["devices"])]       # which GPUs to use is a constraint, also for --fit
    if not native:
        if s.get("split_mode") and s["split_mode"] != "layer":
            a += ["-sm", s["split_mode"]]
        if s.get("ts"):
            a += ["-ts", s["ts"]]
        if s.get("ot"):
            # one -ot with comma-separated rules: current llama.cpp keeps only the LAST of repeated -ot flags
            a += ["-ot", ",".join(s["ot"])]
    if s.get("moe_cache_mib") and caps.get("moe_cache") and not native:
        a += ["--moe-cache-mib", str(int(s["moe_cache_mib"]))]
        if s.get("moe_cache_cpu_share") and caps.get("moe_cache_cpu_share"):
            a += ["--moe-cache-cpu-share", f"{s['moe_cache_cpu_share']:.2f}"]
    if s.get("numa"):
        a += ["--numa", "distribute"]
    lm = s.get("load_mode", "auto")
    if lm != "auto":
        if caps.get("load_mode"):
            a += ["-lm", lm]
        elif lm == "none" and caps.get("no_mmap"):
            a += ["--no-mmap"]
        elif "mlock" in lm:
            a += ["--mlock"]
    if s.get("prio") and caps.get("prio"):
        a += ["--prio", str(s["prio"])]
    if s.get("cpu_mask") and caps.get("cpu_mask", True):
        a += ["-C", s["cpu_mask"], "--cpu-strict", "1"]
    if s.get("parallel") and caps.get("parallel"):
        a += ["-np", str(s["parallel"])]
    if s.get("cache_ram") is not None and caps.get("cache_ram"):
        a += ["-cram", str(int(s["cache_ram"]))]
    a += render_spec(s.get("spec"), caps)
    if s.get("mmproj"):
        a += ["--mmproj", s["mmproj"]]
        if s.get("mmproj_dev") and caps.get("mmproj_device"):
            a += ["-mmdev", s["mmproj_dev"]]
    a += ["--jinja"]
    if not any(x in ("--chat-template", "--chat-template-file") for x in (s.get("extra_args") or [])):
        from .template import args as _template_args     # only for files without a chat template of their own
        a += _template_args(model_path)
    a += list(s.get("extra_args") or [])      # tuner experiments / user passthrough
    return a


def render_spec(spec: dict | None, caps: dict) -> list[str]:
    """Speculative decoding flags (new --spec-* syntax, or legacy --draft-* on old builds)."""
    if not spec or not spec.get("types"):
        return []
    supported = caps.get("spec_types") or []
    types = [t for t in spec["types"] if t in supported] if supported else list(spec["types"])
    a: list[str] = []
    if spec.get("draft"):
        a += ["-md", spec["draft"], "-ngld", str(spec.get("ngl_draft", 99))]
        if spec.get("dev_draft") and caps.get("device_draft"):
            a += ["-devd", spec["dev_draft"]]
    if caps.get("spec_new_flags", True):
        if not types:
            return []
        a += ["--spec-type", ",".join(types)]
        if spec.get("n_max"):
            a += ["--spec-draft-n-max", str(spec["n_max"])]
        if spec.get("draft") and caps.get("spec_draft_ubatch"):
            # drafting only runs small batches; a big draft ubatch just reserves a huge logits buffer
            a += ["--spec-draft-n-ubatch", str(spec.get("n_ubatch", 512))]
        if spec.get("p_min"):
            a += ["--spec-draft-p-min", f"{spec['p_min']:.2f}"]
        if "ngram-mod" in types:
            a += ["--spec-ngram-mod-n-match", str(spec.get("ngram_match", 24)),
                  "--spec-ngram-mod-n-min", str(spec.get("ngram_min", 48)),
                  "--spec-ngram-mod-n-max", str(spec.get("ngram_max", 64))]
    elif spec.get("draft") and caps.get("legacy_draft_flags"):
        a += ["--draft-max", str(spec.get("n_max", 8)), "--draft-min", "1"]
    else:
        return []
    return a


def quote_cmd(argv: list[str]) -> str:
    if platform.system() == "Windows":
        special = set(' |&<>^()"\t')
        return " ".join(f'"{x}"' if (not x or any(c in special for c in x)) else x for x in argv)
    import shlex
    return " ".join(shlex.quote(x) for x in argv)


# ------------------------------------------------------------------ fetch prebuilt llama.cpp
def _cuda_version() -> tuple[int, int] | None:
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _pick_assets(assets: list[dict]) -> list[dict]:
    sysname, arch = platform.system(), platform.machine().lower()
    arch = "arm64" if arch in ("arm64", "aarch64") else "x64"
    plat = {"Windows": "win", "Darwin": "macos"}.get(sysname, "ubuntu")
    names = {a["name"]: a for a in assets if not a["name"].startswith("cudart")}
    cudart = [a for a in assets if a["name"].startswith("cudart")]
    ext = r"\.(zip|tar\.gz)$"

    def first(pattern):
        return next((a for n, a in sorted(names.items()) if re.search(pattern, n)), None)

    picked = None
    drv = _cuda_version() if shutil.which("nvidia-smi") else None
    if drv:
        # newest CUDA build whose version the installed driver supports
        builds = []
        for n, a in names.items():
            m = re.search(rf"bin-{plat}-cuda-(\d+)\.(\d+)-{arch}{ext}", n)
            if m and (int(m.group(1)), int(m.group(2))) <= drv:
                builds.append(((int(m.group(1)), int(m.group(2))), a))
        if builds:
            ver, picked = max(builds, key=lambda x: x[0])
            rt = [c for c in cudart if f"cuda-{ver[0]}.{ver[1]}-{arch}" in c["name"]]
            return [picked] + rt[:1]
    prefs = []
    if plat == "ubuntu" and shutil.which("rocm-smi"):
        prefs.append(rf"bin-ubuntu-rocm-[\d.]+-{arch}{ext}")
    if plat == "macos":
        prefs.append(rf"bin-macos-{arch}{ext}")
    prefs += [rf"bin-{plat}-vulkan-{arch}{ext}", rf"bin-{plat}-cpu-{arch}{ext}", rf"bin-{plat}-{arch}{ext}"]
    for p in prefs:
        picked = first(p)
        if picked:
            return [picked]
    return []


def _extract(name: str, data: bytes, dest: Path) -> None:
    if name.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
    else:
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(dest)


def fetch(dest: Path | None = None, cpu_avx512: bool = False) -> Path:
    dest = (dest or (ROOT / "llama.cpp")).resolve()
    hdr = {"User-Agent": "spillway"}
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
                                 headers=hdr)
    releases = json.load(urllib.request.urlopen(req, timeout=60))
    rel, assets = None, []
    for r in releases:                      # build releases (bNNNN) may be flagged prerelease
        assets = _pick_assets(r.get("assets", []))
        if assets:
            rel = r
            break
    if not rel:
        raise RuntimeError("No prebuilt llama.cpp for this platform. Build it from source "
                           "(https://github.com/ggml-org/llama.cpp) and run: spillway config --llama-dir <bin folder>")
    dest.mkdir(parents=True, exist_ok=True)
    for a in assets:
        print(f"downloading {a['name']} ({a['size']/1024**2:.0f} MB) ...", flush=True)
        data = urllib.request.urlopen(urllib.request.Request(a["browser_download_url"], headers=hdr),
                                      timeout=900).read()
        _extract(a["name"], data, dest)
    found = next(dest.rglob(f"llama-server{EXE}"), None)
    if found and EXE:
        # CUDA runtime DLLs must sit next to the executables on Windows
        for dll in dest.glob("*.dll"):
            if dll.parent != found.parent and not (found.parent / dll.name).exists():
                shutil.copy2(dll, found.parent / dll.name)
    cfg = load_config()
    cfg["llama_dir"] = str(found.parent if found else dest)
    cfg["llama_release"] = rel.get("tag_name")
    save_config(cfg)
    print(f"llama.cpp {rel.get('tag_name')} installed to {cfg['llama_dir']}")
    return Path(cfg["llama_dir"])
