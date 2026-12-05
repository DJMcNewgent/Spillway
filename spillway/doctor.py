"""`spillway doctor`: find the things that silently cost tokens per second."""
from __future__ import annotations

import platform
import re
import shutil
import subprocess

from .hardware import Hardware
from .llama import find_binary, capabilities

OK, WARN, INFO = "ok  ", "WARN", "info"


def _run(cmd: list[str], timeout: int = 20) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
        return (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def check(hw: Hardware, model=None, extra_dirs=None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    add = lambda lvl, msg: out.append((lvl, msg))

    # ---------------- llama.cpp build
    server = find_binary("llama-server")
    if not server:
        add(WARN, "llama.cpp not found. Run `spillway fetch-llama` (downloads the right build for this machine).")
    else:
        ver = _run([server, "--version"])
        m = re.search(r"version:\s*(\S+)", ver)
        add(OK, f"llama-server {m.group(1) if m else '?'} at {server}")
        caps = capabilities(server)
        backends = sorted({re.sub(r"\d+$", "", d["name"]) for d in caps.get("devices", [])})
        has_nv = any(g.vendor == "nvidia" for g in hw.gpus)
        if has_nv and "CUDA" not in backends:
            add(WARN, f"NVIDIA GPU present but this llama.cpp build sees {backends or 'no GPUs'}; "
                      f"a CUDA build is usually much faster. Run `spillway fetch-llama`.")
        elif backends:
            add(OK, f"GPU backends: {', '.join(backends)} ({len(caps.get('devices', []))} devices)")
        feats = [("expert cache (--moe-cache-mib)", caps.get("moe_cache")),
                 ("MTP speculative decoding", "draft-mtp" in caps.get("spec_types", [])),
                 ("n-gram speculative decoding", "ngram-mod" in caps.get("spec_types", [])),
                 ("draft-model speculative decoding", "draft-simple" in caps.get("spec_types", [])
                  or caps.get("legacy_draft_flags")),
                 ("tensor-parallel split (-sm tensor)", "tensor" in caps.get("split_modes", [])),
                 ("quantized KV cache", "q8_0" in caps.get("kv_types", []))]
        missing = [n for n, ok in feats if not ok]
        add(OK if not missing else WARN,
            "features: " + ", ".join(n for n, ok in feats if ok)
            + (f"; MISSING: {', '.join(missing)} (update with `spillway fetch-llama`)" if missing else ""))
        probe = _run([server, "--list-devices"])
        cpu_be = re.search(r"loaded CPU backend from .*?ggml-cpu-?([\w-]*)\.(dll|so|dylib)", probe)
        if cpu_be:
            variant = cpu_be.group(1) or "generic"
            weak = variant in ("generic", "x64", "sse42", "sandybridge", "haswell") and hw.cpu.avx512
            add(WARN if weak else OK, f"CPU backend variant: {variant}"
                + (" (your CPU has AVX-512 but a weaker variant loaded)" if weak else ""))

    # ---------------- CPU / RAM
    if not hw.cpu.avx2:
        add(WARN, "CPU lacks AVX2: anything on the CPU will be slow.")
    m = hw.memory
    pct = m.available_mb / max(1, m.total_mb)
    if pct < 0.5:
        hogs = ""
        try:
            import psutil
            procs = sorted(psutil.process_iter(["name", "memory_info"]),
                           key=lambda p: (p.info["memory_info"].rss if p.info["memory_info"] else 0), reverse=True)[:4]
            hogs = ", ".join(f"{p.info['name']} {p.info['memory_info'].rss/1024**3:.1f} GB" for p in procs)
        except Exception:
            pass
        add(WARN, f"Only {m.available_mb/1024:.0f} of {m.total_mb/1024:.0f} GB RAM free. Biggest users: {hogs}")
    else:
        add(OK, f"RAM: {m.available_mb/1024:.0f} of {m.total_mb/1024:.0f} GB free, ~{m.bandwidth_gbs:.0f} GB/s")

    # ---------------- GPUs
    for g in hw.gpus:
        used = g.total_mb - g.free_mb
        if used > 1500:
            add(WARN, f"GPU{g.index} {g.name}: {used/1024:.1f} GB already in use by other programs "
                      f"(browsers, games, other model servers).")
        if g.pcie_width and (g.pcie_width < 8 or (g.pcie_gen and g.pcie_gen < 3)):
            add(WARN, f"GPU{g.index} on PCIe {g.pcie_gen}.0 x{g.pcie_width}: prompt processing with experts in RAM "
                      f"will be slower; an x16 slot helps.")
    if hw.gpus and hw.gpus[0].vendor == "nvidia":
        apps = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
        apps = [a.strip() for a in apps.splitlines()
                if re.search(r"\d+\s*MiB", a) and "llama" not in a.lower()]   # WDDM often reports N/A
        if apps:
            add(INFO, "processes using VRAM: " + "; ".join(apps[:6]))

    # ---------------- OS
    if platform.system() == "Windows":
        plan = _run(["powercfg", "/getactivescheme"])
        if plan and not re.search(r"high performance|ultimate", plan, re.I):
            name = re.search(r"\((.+)\)", plan)
            add(WARN, f"Power plan is '{name.group(1) if name else plan.strip()}'. 'High performance' or "
                      f"'Ultimate Performance' keeps CPU clocks up during CPU-side expert work.")
        if any(g.vendor == "nvidia" for g in hw.gpus):
            add(INFO, "NVIDIA Control Panel > Manage 3D settings > 'CUDA - Sysmem Fallback Policy' = "
                      "'Prefer No Sysmem Fallback'. Otherwise an overfull GPU silently spills into shared "
                      "memory and runs many times slower instead of reporting out-of-memory.")
    if hw.cpu.numa_nodes > 1:
        add(INFO, f"{hw.cpu.numa_nodes} NUMA nodes: Spillway adds --numa distribute.")

    # ---------------- model specific
    if model is not None:
        from . import spec as specmod
        if model.has_mtp:
            add(OK, "model has built-in MTP heads: speculative decoding without a draft model.")
        found = specmod.find_candidates(model, extra_dirs)
        if found.get("mtp_variant"):
            add(INFO, f"an MTP-enabled copy of this model exists: {found['mtp_variant']}")
        for d in found.get("dflash", []):
            add(OK, f"DFlash drafter found: {d['path']} ({d['size']/1024**3:.1f} GB, {d['block']}-token blocks)")
        for h in found.get("mtp_heads", []):
            add(OK, f"standalone MTP draft head found: {h['path']} ({h['size']/1024**3:.1f} GB)")
        for d in found.get("drafts", []):
            add(INFO, f"compatible draft model: {d['path']} ({d['size']/1024**3:.1f} GB)")
        if model.is_moe and server and not capabilities(server).get("moe_cache"):
            add(WARN, "MoE model but your llama.cpp has no expert cache; updating could be up to ~2x faster.")
    return out


def report(hw: Hardware, model=None, extra_dirs=None) -> str:
    return "\n".join(f"[{lvl}] {msg}" for lvl, msg in check(hw, model, extra_dirs))
