"""Draft models that are published for a model but not on disk: find them and offer to download them.

A drafter is often the largest single speed gain, and most people never learn one exists for their model. The lookup
asks Hugging Face which files the model's own repository (and the same repository name under the publishers that
ship drafters) contains, reads only the header of each candidate to be sure it fits this model, and then asks before
downloading anything. Set SPILLWAY_OFFLINE=1 (or pass --offline) to never contact the internet.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .llama import ROOT
from .model import ModelInfo, quick_meta, read_header_kv

GiB = 1024 ** 3
PUBLISHERS = ("unsloth", "ggml-org", "lmstudio-community", "bartowski")
API = "https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
FILE = "https://huggingface.co/{repo}/resolve/main/{path}"
NAME_RE = re.compile(r"(^|/)(mtp-|dflash-)[^/]*\.gguf$|assistant[^/]*\.gguf$", re.I)
REPO_RE = re.compile(r"^[\w.\-]+/[\w.\-]+$")
CACHE = ROOT / "profiles" / "draft_lookup.json"
HDR = {"User-Agent": "spillway"}


def repo_candidates(model: ModelInfo) -> list[str]:
    """Repositories worth asking, most likely first. Folder names are only used when the folder layout shows the
    model came from Hugging Face (its cache, or LM Studio's publisher/repo folders), so private folder and model
    names are never sent anywhere."""
    parts = Path(model.path).resolve().parts
    low = [p.lower() for p in parts]
    repos, names = [], []
    for part in parts:                                   # Hugging Face cache layout: models--org--name
        if part.startswith("models--") and part.count("--") >= 2:
            _, org, name = part.split("--", 2)
            repos.append(f"{org}/{name}")
            names.append(name)
    quant_dir = bool(re.match(r"^(ud-)?(i?q\d|f16|bf16|f32)", low[-2])) if len(low) >= 2 else False
    for up in ((2,) if quant_dir else (1, 2)):           # LM Studio layout: publisher/repo/[quant folder/]file
        if (len(parts) >= up + 3 and low[-up - 2] not in ("models", "hub")
                and any(x in ("lmstudio", ".lmstudio", "lm-studio") for x in low[:-up - 2])):
            repos.append(f"{parts[-up - 2]}/{parts[-up - 1]}")
            names.append(parts[-up - 1])
    try:
        kv = read_header_kv(model.files[0])
    except (OSError, ValueError):
        kv = {}
    base = str(kv.get("general.base_model.0.repo_url") or "").rstrip("/").rsplit("/", 1)[-1]
    if base and "huggingface.co" in str(kv.get("general.base_model.0.repo_url")):
        names.append(base + "-GGUF")
    for n in names:
        repos += [f"{pub}/{n}" for pub in PUBLISHERS]
    out = []
    for r in repos:
        if REPO_RE.match(r) and r not in out:
            out.append(r)
    return out[:12]


def _list_files(repo: str) -> list[tuple[str, int]]:
    try:
        with urllib.request.urlopen(urllib.request.Request(API.format(repo=repo), headers=HDR), timeout=8) as r:
            data = json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return []
    return [(d["path"], int((d.get("lfs") or {}).get("size") or d.get("size") or 0))
            for d in data if isinstance(d, dict) and d.get("type") == "file"]


def _remote_meta(repo: str, path: str) -> dict | None:
    """Metadata of a remote GGUF from its first 24 MB (the header), without downloading the weights."""
    tmp = ROOT / "profiles" / "tmp_header.gguf"
    try:
        req = urllib.request.Request(FILE.format(repo=repo, path=path), headers={**HDR, "Range": "bytes=0-25165823"})
        with urllib.request.urlopen(req, timeout=30) as r:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(r.read(25165824))
        return quick_meta(str(tmp))
    except (urllib.error.URLError, OSError):
        return None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _fits(model: ModelInfo, meta: dict | None) -> str:
    """'dflash', 'mtp' or '' : the same rules spec.find_candidates applies to files on disk."""
    if not meta:
        return ""
    if (meta.get("arch") == "dflash" and meta.get("n_embd") == model.n_embd
            and 0 < meta.get("dflash_max_layer", 0) < model.n_layer):
        return "dflash"
    if meta.get("arch") == model.arch + "-assistant" and meta.get("nextn", 0) > 0 and meta.get("n_embd_out") == model.n_embd:
        return "mtp"
    if (meta.get("arch") == model.arch and meta.get("nextn", 0) > 0
            and meta.get("block_count", 0) - meta.get("nextn", 0) == model.n_layer):
        return "mtp"
    return ""


def _rank(path: str) -> int:
    n = path.upper()
    if "Q8" in n:
        return 0
    if not re.search(r"(Q\d|F16|BF16|F32)", n):
        return 1                                         # the publisher's default file
    return 3 if re.search(r"(F16|BF16|F32)", n) else 2


def find_remote(model: ModelInfo) -> list[dict]:
    """At most one drafter of each kind (draft head, DFlash) that fits this model: [{'repo','path','size','kind'}]."""
    target = sum(os.path.getsize(f) for f in model.files)
    cap = min(0.12 * target, 4 * GiB)
    found: dict[str, dict] = {}
    for repo in repo_candidates(model):
        files = [(p, s) for p, s in _list_files(repo) if NAME_RE.search(p) and 0 < s <= cap]
        for kind in ("mtp", "dflash"):
            if kind in found:
                continue
            group = sorted((f for f in files if ("dflash" in f[0].lower()) == (kind == "dflash")),
                           key=lambda f: (_rank(f[0]), f[1]))
            for path, size in group[:2]:
                if _fits(model, _remote_meta(repo, path)) == kind:
                    found[kind] = {"repo": repo, "path": path, "size": size, "kind": kind}
                    break
        if len(found) == 2:
            break
    return list(found.values())


def _download(item: dict, dest_dir: Path) -> Path:
    dest = dest_dir / Path(item["path"]).name
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(FILE.format(repo=item["repo"], path=item["path"]), headers=HDR)
    done, t_last = 0, 0.0
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(4 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if time.time() - t_last > 2:
                t_last = time.time()
                print(f"\r   {dest.name}: {done / 2**20:,.0f} of {item['size'] / 2**20:,.0f} MB", end="", flush=True)
    print(f"\r   {dest.name}: {done / 2**20:,.0f} MB, done" + " " * 20)
    if item["size"] and done != item["size"]:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"download of {dest.name} was cut short ({done} of {item['size']} bytes)")
    os.replace(part, dest)
    return dest


def _cache() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def offer(model: ModelInfo, yes: bool = False, force: bool = False) -> list[str]:
    """Look for published drafters, ask, download next to the model. Returns the paths downloaded.
    Remembers for 14 days that nothing exists or that the answer was no (force=True asks again)."""
    if os.environ.get("SPILLWAY_OFFLINE"):
        return []
    key = f"{os.path.abspath(model.path)}|{os.path.getsize(model.files[0])}"
    cache = _cache()
    ent = cache.get(key)
    if ent and not force and time.time() - ent.get("at", 0) < 14 * 86400 and (ent.get("declined") or not ent.get("found")):
        return []
    print("Checking whether a draft model is published for this model ...", flush=True)
    found = find_remote(model)
    ent = {"at": time.time(), "found": found, "declined": False}

    def remember():
        cache[key] = ent
        try:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    remember()
    if not found:
        if force:
            print("None found.")
        return []
    names = {"mtp": "draft head", "dflash": "DFlash drafter"}
    total = sum(f["size"] for f in found)
    print("A draft model made for this model is published but not on this machine. Drafting is usually the largest "
          "single speed gain.")
    for f in found:
        print(f"   {names[f['kind']]}: {Path(f['path']).name}, {f['size'] / 2**20:,.0f} MB, from huggingface.co/{f['repo']}")
    dest = Path(model.path).resolve().parent
    if not yes:
        if not (sys.stdin and sys.stdin.isatty()):
            print(f"To download: spillway fetch-draft \"{model.path}\"")
            return []
        try:
            ans = input(f"Download {total / 2**30:.2f} GB into {dest}? [Y/n] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans in ("n", "no"):
            ent["declined"] = True
            remember()
            print("Skipped. `spillway fetch-draft MODEL` downloads it later.")
            return []
    got = []
    for f in found:
        try:
            got.append(str(_download(f, dest)))
        except (urllib.error.URLError, OSError, RuntimeError) as e:
            print(f"\n   could not download {Path(f['path']).name}: {e}")
    return got
