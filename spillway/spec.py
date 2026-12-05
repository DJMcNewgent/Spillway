"""Speculative decoding discovery.

Three ways to get more than one token per forward pass of the big model:

1. MTP (multi-token prediction): some GGUFs ship their own draft head(s) (`nextn` layers).
   Nothing extra to download or load. Best option when present.
2. Draft model: a small model that shares the big model's tokenizer guesses ahead, the big
   model verifies a whole run of guesses in one pass. Found automatically by scanning your
   model folders and comparing tokenizer fingerprints.
3. N-gram drafting: no extra model at all; reuses repeated text from the context. Great for
   code edits, summaries, and reasoning models that repeat themselves; near free otherwise.

Whether any of these is actually faster depends on the hardware split (verifying several
tokens touches more MoE experts, which costs more when they live in system RAM), so the
tuner measures each option; this module only finds the candidates.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .model import ModelInfo, quick_meta, _split_parts

from .paths import ROOT
CACHE = ROOT / "profiles" / "gguf_index_v6.json"


def default_search_dirs(model: ModelInfo, extra: list[str] | None = None) -> list[Path]:
    home = Path.home()
    dirs = [Path(d) for d in (extra or [])]
    p = Path(model.path).resolve().parent
    dirs += [p, p.parent, p.parent.parent]                      # siblings, publisher folder, models root
    dirs += [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models",
             home / ".cache" / "huggingface" / "hub", home / ".cache" / "llama.cpp", home / "models",
             home / "Models"]
    seen, out = set(), []
    for d in dirs:
        try:
            r = d.resolve()
        except OSError:
            continue
        if r.is_dir() and r not in seen and r != Path(r.anchor):
            seen.add(r)
            out.append(r)
    return out


def _scan(dirs: list[Path], max_depth: int = 5, limit: int = 4000) -> list[Path]:
    found: list[Path] = []
    for root in dirs:
        base_depth = len(root.parts)
        for cur, sub, files in os.walk(root):
            if len(Path(cur).parts) - base_depth >= max_depth:
                sub[:] = []
            sub[:] = [s for s in sub if not s.startswith(".") or s in (".lmstudio", ".cache")]
            for f in files:
                if f.lower().endswith(".gguf"):
                    # only the first shard of split models
                    if "-of-" in f and "-00001-of-" not in f:
                        continue
                    found.append(Path(cur) / f)
                    if len(found) >= limit:
                        return found
    return found


def _total_size(p: Path) -> int:
    """Size of a model on disk, summing all shards of a split GGUF."""
    try:
        return sum(os.path.getsize(f) for f in _split_parts(str(p)))
    except OSError:
        return 0


def _index(paths: list[Path]) -> dict[str, dict]:
    """Metadata for each GGUF, cached by path + size + mtime so rescans are fast."""
    try:
        cache = json.loads(CACHE.read_text())
    except (OSError, json.JSONDecodeError):
        cache = {}
    out, dirty = {}, False
    for p in paths:
        try:
            st = p.stat()
        except OSError:
            continue
        key = f"{p}|{st.st_size}|{int(st.st_mtime)}"
        meta = cache.get(key)
        if meta is None:
            meta = quick_meta(str(p)) or {"bad": True}
            meta["size"] = _total_size(p)
            meta["split"] = "-of-" in p.name
            cache[key] = meta
            dirty = True
        if not meta.get("bad"):
            out[str(p)] = meta
    if dirty:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    return out


def find_candidates(model: ModelInfo, extra_dirs: list[str] | None = None) -> dict:
    """Return {'mtp_variant': path|None, 'drafts': [{'path', 'size', 'name'}...]} for this model."""
    target = quick_meta(model.files[0]) or {}
    target_size = sum(os.path.getsize(f) for f in model.files)
    draft_cap = min(0.35 * model.active_bytes, 8 * 1024 ** 3)

    def worth_reading(p: Path) -> bool:
        """Only files whose size could make them a draft or an MTP copy get their header read."""
        try:
            size = p.stat().st_size
        except OSError:
            return False
        if "mmproj" in p.name.lower():
            return False
        size = _total_size(p)
        if model.has_mtp:
            return size <= draft_cap
        # draft models, standalone MTP heads (up to ~12% of the model), or MTP-enabled copies
        return size <= max(draft_cap, 0.12 * target_size) or 0.4 * target_size < size < 1.6 * target_size

    paths = [p for p in _scan(default_search_dirs(model, extra_dirs)) if worth_reading(p)]
    idx = _index(paths)
    me = {str(Path(f).resolve()) for f in model.files}
    drafts, mtp_variant, mtp_heads, dflash = [], None, [], []
    for path, meta in idx.items():
        if str(Path(path).resolve()) in me or meta.get("is_mmproj"):
            continue
        size = meta["size"]
        # DFlash drafter for this model: same width, reads layers the model has
        if (meta.get("arch") == "dflash" and meta.get("n_embd") == model.n_embd
                and 0 < meta.get("dflash_max_layer", 0) < model.n_layer and not meta.get("split")):
            dflash.append({"path": path, "size": size, "block": meta.get("dflash_block") or 8,
                           "lilicorr": bool(meta.get("lilicorr")), "v2": bool(meta.get("dflash_v2"))})
            continue
        # a separate draft head published for this model (Gemma 4 "assistant"): matched by the width it writes
        if (not model.has_mtp and meta.get("arch") == model.arch + "-assistant" and meta.get("nextn", 0) > 0
                and meta.get("n_embd_out") == model.n_embd and not meta.get("split")):
            mtp_heads.append({"path": path, "size": size, "name": meta.get("name", Path(path).name),
                              "assistant": True})
            continue
        if meta.get("arch") == "dflash" or str(meta.get("arch") or "").endswith("-assistant"):
            continue        # a drafter or head built for another model cannot draft on its own (it only fails to load)
        tok_ok = bool(target.get("tok_hash")) and meta.get("tok_hash") == target["tok_hash"]
        head_shape_ok = (meta.get("arch") == model.arch and meta.get("nextn", 0) > 0
                         and meta.get("block_count", 0) - meta.get("nextn", 0) == model.n_layer)
        if not tok_ok and not (head_shape_ok and not meta.get("tok_hash")):
            continue
        # a standalone MTP draft head for this model (only the nextn block): use with -md + draft-mtp
        if (not model.has_mtp and meta.get("nextn", 0) > 0 and meta.get("arch") == model.arch
                and size < 0.12 * target_size and not meta.get("split")):
            mtp_heads.append({"path": path, "size": size, "name": meta.get("name", Path(path).name)})
            continue
        # an MTP-enabled copy of the same model (same arch, one more block, similar size)
        if (not model.has_mtp and meta.get("nextn", 0) > 0 and meta.get("arch") == model.arch
                and abs(meta.get("block_count", 0) - meta.get("nextn", 0) - model.n_layer) <= 0
                and 0.4 * target_size < size < 1.6 * target_size):
            if mtp_variant is None or abs(size - target_size) < abs(os.path.getsize(mtp_variant) - target_size):
                mtp_variant = path
            continue
        # a classic draft model: much smaller than what the big model reads per token
        if size <= draft_cap and meta.get("nextn", 0) == 0 and not meta.get("split"):
            drafts.append({"path": path, "size": size, "name": meta.get("name", Path(path).name),
                           "moe": meta.get("experts", 0) > 1})
    # prefer dense drafts around 1/20 of the active weights: big enough to guess well, small enough to be cheap
    ideal = model.active_bytes / 20
    drafts.sort(key=lambda d: (d["moe"], abs((d["size"] - ideal) / ideal)))
    mtp_heads.sort(key=lambda d: d["size"])
    dflash.sort(key=lambda d: -d["size"])          # prefer the higher-precision drafter
    return {"mtp_variant": mtp_variant, "drafts": drafts[:3], "mtp_heads": mtp_heads[:2], "dflash": dflash[:1]}


def find_mmproj(model: ModelInfo) -> str | None:
    """The image projector for this model, if one sits in the same folder: a `clip` GGUF whose projection width
    equals the model's width (true for every pair checked: Qwen, Gemma 4, Nemotron). Smallest file wins."""
    from .model import read_header_kv
    best = None
    try:
        files = sorted(Path(model.path).resolve().parent.glob("*.gguf"))
    except OSError:
        return None
    for f in files:
        if "mmproj" not in f.name.lower():
            continue
        try:
            kv = read_header_kv(str(f))
        except (OSError, ValueError):
            continue
        dim = kv.get("clip.vision.projection_dim") or kv.get("clip.audio.projection_dim")
        if kv.get("general.architecture") == "clip" and dim == model.n_embd:
            if best is None or f.stat().st_size < best.stat().st_size:
                best = f
    return str(best) if best else None


def spec_options(model: ModelInfo, caps: dict, found: dict | None, cpu_heavy: bool) -> list[tuple[str, dict]]:
    """Speculative configs worth benchmarking, best guess first. [] means plain decoding only."""
    types = set(caps.get("spec_types") or [])
    opts: list[tuple[str, dict]] = []
    if model.has_mtp and "draft-mtp" in types:
        # MoE with experts in RAM: verifying k tokens touches more experts, so keep drafts short
        ns = (1, 2) if (model.is_moe and cpu_heavy) else (2, 3)
        for n in ns:
            opts.append((f"MTP n={n}", {"types": ["draft-mtp"], "n_max": n}))
    dtype = "draft-dflash2" if "draft-dflash2" in types else ("draft-dflash" if "draft-dflash" in types else None)
    if found and found.get("dflash") and (dtype or "draft-dflash" in types):
        d = found["dflash"][0]
        if d.get("lilicorr") and "draft-dflash" in types:
            dt, ns, kind = "draft-dflash", (6, 4), "LiLiCorr"      # NVIDIA's recipe for Nemotron 3.5 Bolt uses 6
        else:
            dt = "draft-dflash" if (not d.get("v2") and "draft-dflash" in types) else dtype
            ns, kind = (max(2, d["block"] // 2), d["block"]), "DFlash"
        for n in ns:
            if dt:
                opts.append((f"{kind} {Path(d['path']).name} n={n}",
                             {"types": [dt], "draft": d["path"], "draft_size": d["size"], "n_max": n}))
    if found and found.get("mtp_heads") and "draft-mtp" in types and not model.has_mtp:
        h = found["mtp_heads"][0]
        # a head with its own MoE block costs a real forward pass per drafted token: draft only when
        # confident (p_min) and not too deep
        if h.get("assistant"):
            # a light head made for drafting: the published guides run it at 2 to 4 tokens with no threshold
            for n in (4, 2):
                opts.append((f"MTP head {Path(h['path']).name} n={n}",
                             {"types": ["draft-mtp"], "draft": h["path"], "draft_size": h["size"], "n_max": n}))
        else:
            for n, pm in ((3, 0.75), (2, 0.6)):
                opts.append((f"MTP head {Path(h['path']).name} n={n} p={pm}",
                             {"types": ["draft-mtp"], "draft": h["path"], "draft_size": h["size"],
                              "n_max": n, "p_min": pm}))
    if found and found.get("drafts") and "draft-simple" in types and not model.has_mtp:
        d = found["drafts"][0]
        for n in ((4, 8) if not model.is_moe else (3, 6)):
            opts.append((f"draft {Path(d['path']).name} n={n}",
                         {"types": ["draft-simple"], "draft": d["path"], "draft_size": d["size"], "n_max": n}))
    if "ngram-mod" in types:
        if model.is_moe:
            ng = {"ngram_match": 24, "ngram_min": 48, "ngram_max": 64}
        else:
            ng = {"ngram_match": 16, "ngram_min": 16, "ngram_max": 32}
        opts.append(("ngram-mod", {"types": ["ngram-mod"], **ng}))
    return opts


def combine(primary: dict, ngram: dict) -> dict:
    """Model drafting plus n-gram drafting (n-gram takes precedence when it has a match)."""
    out = dict(primary)
    out["types"] = list(primary["types"]) + ["ngram-mod"]
    for k in ("ngram_match", "ngram_min", "ngram_max"):
        out[k] = ngram[k]
    return out
