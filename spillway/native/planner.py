"""Decides how to run a model on this machine: the native engine when the architecture is supported and the model
fits one GPU, otherwise llama.cpp with tuned placement across GPUs, CPU and RAM."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

from . import gguf_meta

GiB = 1024 ** 3
ROOT = Path(__file__).resolve().parent.parent.parent   # the Spillway folder

# Architectures the native engine implements, with the exact shapes its kernels are written for.
NATIVE = {
    "qwen35moe": {"embedding_length": 2048, "expert_feed_forward_length": 512, "expert_count": 256,
                  "expert_used_count": 8, "attention.head_count": 16, "attention.head_count_kv": 2,
                  "attention.key_length": 256, "ssm.state_size": 128, "ssm.group_count": 16,
                  "ssm.time_step_rank": 32, "ssm.inner_size": 4096, "ssm.conv_kernel": 4},
}
NATIVE_TYPES = {0, 8, 12, 14}       # F32, Q8_0, Q4_K, Q6_K
# attention layers of the main stack, plus the MTP draft block when the file has one (it keeps its own KV cache)
KV_BYTES_PER_TOKEN = {"qwen35moe": lambda m: (sum(1 for i in range(int(m.a("block_count", 40)) - int(m.a("nextn_predict_layers", 0)))
                                                  if (i + 1) % int(m.a("full_attention_interval", 4)) == 0)
                                              + int(m.a("nextn_predict_layers", 0))) * 2048 + 1200}


@dataclass
class GpuInfo:
    index: int
    name: str
    total_mb: int
    free_mb: int
    bandwidth_gbs: float


@dataclass
class Choice:
    backend: str                     # native | llama
    reason: str
    gpu: int | None = None
    gpu_name: str = ""
    ctx: int = 0
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.backend == "native":
            s = f"backend: native engine on GPU {self.gpu} ({self.gpu_name}), context {self.ctx or 'auto'}"
        else:
            s = "backend: llama.cpp with tuned placement across GPUs, CPU and RAM"
        return "\n".join([s, f"why: {self.reason}"] + [f"note: {n}" for n in self.notes])

    def to_dict(self):
        return asdict(self)


def spillway_dir() -> Path | None:
    return ROOT


def detect_gpus() -> list[GpuInfo]:
    try:
        from ..hardware import detect_nvidia
        return [GpuInfo(g.index, g.name, g.total_mb, g.free_mb, g.bandwidth_gbs) for g in detect_nvidia()]
    except Exception:
        pass
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        gpus.append(GpuInfo(int(p[0]), p[1], int(float(p[2])), int(float(p[3])), 500.0))
    return gpus


def native_support(m) -> str | None:
    """None if the native engine can run this file, else the reason it cannot."""
    shape = NATIVE.get(m.arch)
    if shape is None:
        return f"architecture {m.arch!r} is not in the native engine yet"
    for k, v in shape.items():
        if int(m.a(k, v)) != v:
            return f"{m.arch} variant with {k}={m.a(k)} (native kernels are built for {v})"
    # tensors of the multi-token-prediction block(s) at the end of the stack are not used by the main model
    n_main = int(m.a("block_count", 40)) - int(m.a("nextn_predict_layers", 0))

    def in_main(name: str) -> bool:
        p = name.split(".")
        return not (p[0] == "blk" and len(p) > 1 and p[1].isdigit() and int(p[1]) >= n_main)

    bad = sorted({t[0] for n, t in m.tensors.items() if in_main(n)} - NATIVE_TYPES)
    if bad:
        return f"tensor types {bad} not in the native kernels yet (F32, Q8_0, Q4_K, Q6_K are)"
    lib = ROOT / "engine" / ("spillway_engine.dll" if sys.platform == "win32" else "libspillway_engine.so")
    if not lib.exists():
        return "native engine library not built (run engine/build.bat)"
    return None


def _commit_free_gib() -> float:
    """Commit charge Windows can still hand out (RAM + page file - committed). GPU memory and locked RAM both count."""
    if sys.platform != "win32":
        return 1e9
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
            "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
    s = MS(); s.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPageFile / GiB


Q4_SLOT_MIB = 3072000 / 2 ** 20      # one expert in the cache (N4 format)


def choose_q4(m, model: str, ctx: int, gpu: int | None, backend: str | None) -> Choice:
    """Qwen3.8 Flash Next: 48 layers split across up to two GPUs, experts cached per GPU and refilled from locked RAM."""
    lib = ROOT / "engine" / "spillway_q4.dll"
    if backend is None and os.environ.get("SPILLWAY_Q4_NATIVE") != "1":
        # measured 2026-11-23 on the same prompts: llama.cpp with the DFlash2 drafter is faster than the native engine on
        # this model in every case (new text 85 vs 51 tok/s, long prompts 361 vs 82 tok/s), so it stays the default
        return Choice("llama", "the llama.cpp backend with the DFlash2 drafter is faster on this model today "
                               "(the native engine is experimental: --backend native)")
    if backend == "llama" or not lib.exists():
        if backend == "native":
            raise SystemExit("engine\\spillway_q4.dll is not built (run engine\\q4_build.bat)")
        return Choice("llama", "requested" if backend == "llama" else "engine\\spillway_q4.dll is not built")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    gpus = [g for g in detect_gpus() if gpu is None or g.index == gpu]
    gpus = sorted(gpus, key=lambda g: (g.bandwidth_gbs, "4090" in g.name, g.free_mb), reverse=True)[:2]
    if not gpus:
        raise SystemExit("no NVIDIA GPU found for the native engine")
    exps = 51.0                                                     # GiB of expert tensors in the IQ3_M file, locked in RAM
    dense_mb = 2700 if len(gpus) == 2 else 4700                     # dense tensors + buffers + state per GPU
    slots = [max(0, int((g.free_mb - dense_mb - 900) / Q4_SLOT_MIB)) for g in gpus]
    notes = []
    commit = _commit_free_gib()
    pin = commit - exps - 6 > 12                                     # leave room for at least small caches
    budget_mib = (commit - (exps if pin else 0) - 6) * 1024 - dense_mb * len(gpus)
    want_mib = sum(slots) * Q4_SLOT_MIB
    if want_mib > budget_mib > 0:
        slots = [int(s * budget_mib / want_mib) for s in slots]
        notes.append(f"expert caches cut to {sum(slots)} slots: Windows has {commit:.0f} GiB of commit left and {exps:.0f} GiB of "
                     f"experts are locked in RAM (a larger page file lifts this)")
    if not pin:
        notes.append("not enough memory to lock the experts in RAM: cache misses will be slow")
    if min(slots) < 1500:
        raise SystemExit(f"not enough free GPU memory for the expert caches ({slots} slots)")
    split = 24 if len(gpus) == 2 else 0
    os.environ.setdefault("SPW_Q4_DEVICES", ",".join(str(g.index) for g in gpus))
    os.environ.setdefault("SPW_Q4_SLOTS", ",".join(str(s) for s in slots))
    os.environ.setdefault("SPW_Q4_SPLIT", str(split or 24))
    os.environ.setdefault("SPW_Q4_PIN", "1" if pin else "0")
    names = " + ".join(g.name for g in gpus)
    notes.append(f"layers 0 to {split - 1} on GPU {gpus[0].index}, the rest on GPU {gpus[1].index}; expert cache {slots[0]} and {slots[1]} slots"
                 if len(gpus) == 2 else f"all layers on GPU {gpus[0].index}; expert cache {slots[0]} slots")
    notes.append("context is 2048 tokens in this engine version")
    return Choice("native", f"{m.arch} is supported natively; {exps:.0f} GiB of experts stay in RAM and each GPU caches the ones in use",
                  gpu=gpus[0].index, gpu_name=names, ctx=2048, notes=notes)


G4_TYPES = {0, 2, 6, 8, 12, 14}     # F32, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K


def g4_support(m) -> str | None:
    """None if the Gemma 4 engine can run this file, else the reason it cannot."""
    if int(m.a("expert_count", 0)) <= 0:
        return "gemma4 without experts is not in the native engine yet (the 26B A4B kind is)"
    if int(m.a("expert_count", 0)) > 256 or int(m.a("expert_used_count", 0)) > 8:
        return "more experts per token than the native kernels handle"
    if int(m.a("embedding_length", 0)) % 256 or int(m.a("embedding_length_per_layer", 0) or 0) > 0 or int(m.a("attention.shared_kv_layers", 0) or 0) > 0:
        return "gemma4 variant with per layer embeddings, shared caches or an odd width (not in the native engine yet)"
    bad = sorted({t[0] for t in m.tensors.values()} - G4_TYPES)
    if bad:
        return f"tensor types {bad} not in the Gemma 4 kernels yet"
    emb = m.tensors.get("token_embd.weight")
    if emb is None or emb[0] != 14:
        return "token embedding is not Q6_K (the only kind the Gemma 4 engine reads so far)"
    return None


def choose_g4(m, model: str, ctx: int, gpu: int | None, backend: str | None) -> Choice:
    """Gemma 4 with experts on one GPU. The default since 2026-12-03: ahead of tuned llama.cpp on short requests and on
    24k and 57k token prompts, with reasoning, tools and structured output. Requests with images are handed to
    llama.cpp by the server. SPILLWAY_G4_NATIVE=0 or --backend llama keeps llama.cpp."""
    lib = ROOT / "engine" / ("spillway_g4.dll" if sys.platform == "win32" else "libspillway_g4.so")
    why_not = g4_support(m)
    if not why_not and not lib.exists():
        why_not = "engine\\spillway_g4.dll is not built (run engine\\g4_build.bat)"
    want = backend == "native" or (backend is None and os.environ.get("SPILLWAY_G4_NATIVE", "1") != "0")
    if backend == "llama" or not want or why_not:
        if backend == "native" and why_not:
            raise SystemExit(f"native engine cannot run this model: {why_not}")
        return Choice("llama", "requested" if backend == "llama" else why_not or
                      "SPILLWAY_G4_NATIVE=0 is set")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    asked = ctx
    ctx = 4096 if ctx <= 0 else max(2048, ctx)                         # what must fit at least
    size = Path(model).stat().st_size
    # weights (Q4_K grows 5.5% when repacked), cache at 0.45 MiB per token, prompt buffers, draft head, CUDA context
    need = size * 1.04 + ctx * 0.45 * 2 ** 20 + 3.2 * GiB
    fits = [g for g in detect_gpus() if g.free_mb * 1024 ** 2 >= need and (gpu is None or g.index == gpu)]
    if not fits:
        if backend == "native":
            raise SystemExit(f"no GPU has {need / GiB:.1f} GiB free for the native Gemma 4 engine")
        return Choice("llama", f"the native engine needs {need / GiB:.1f} GiB free on one GPU")
    best = max(fits, key=lambda g: (g.bandwidth_gbs, "4090" in g.name, g.free_mb))
    return Choice("native", f"{m.arch} with experts is supported natively and fits on {best.name}", gpu=best.index, gpu_name=best.name,
                  ctx=asked if asked > 0 else 0,
                  notes=["context: as many tokens as fit in the card's free memory, set by the engine at load" if asked <= 0 else
                         f"context {asked} if it fits, else what fits",
                         "images: a request with an image is answered by llama.cpp (the server swaps engines, then swaps back)"])


NEMO_DEFAULT = "1"          # native by default since 2026-12-04: ahead of tuned llama.cpp on the three benchmark requests (4.75 s against 5.97 s)


def nemo_support(m) -> str | None:
    """None if the Nemotron engine can run this file, else the reason it cannot."""
    bad = sorted({t[0] for t in m.tensors.values()} - {0, 8, 16, 40})
    if bad:
        return f"tensor types {bad} not in the Nemotron kernels yet"
    emb = m.tensors.get("token_embd.weight")
    if emb is None or emb[0] != 8:
        return "token embedding is not Q8_0 (the only kind the Nemotron engine reads so far)"
    return None


def choose_nemo(m, model: str, ctx: int, gpu: int | None, backend: str | None) -> Choice:
    """Nemotron 3.5 Bolt (nemotron_h_moe) on one GPU, with the drafter file beside the model when there is one.
    SPILLWAY_NEMO_NATIVE=1 or --backend native selects it; llama.cpp stays the default until the native engine is
    ahead on the same requests."""
    lib = ROOT / "engine" / ("spillway_nemo.dll" if sys.platform == "win32" else "libspillway_nemo.so")
    why_not = nemo_support(m)
    if not why_not and not lib.exists():
        why_not = "engine\\spillway_nemo.dll is not built (run engine\\nemo_build.bat)"
    want = backend == "native" or (backend is None and os.environ.get("SPILLWAY_NEMO_NATIVE", NEMO_DEFAULT) != "0")
    if backend == "llama" or not want or why_not:
        if backend == "native" and why_not:
            raise SystemExit(f"native engine cannot run this model: {why_not}")
        return Choice("llama", "requested" if backend == "llama" else why_not or "SPILLWAY_NEMO_NATIVE=0 is set")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    asked = ctx
    ctx = 4096 if ctx <= 0 else max(2048, ctx)
    size = Path(model).stat().st_size
    need = size + ctx * 9500 + 2.2 * GiB                              # weights, caches at 48 KB per token, drafter, buffers, CUDA context
    fits = [g for g in detect_gpus() if g.free_mb * 1024 ** 2 >= need and (gpu is None or g.index == gpu)]
    if not fits:
        if backend == "native":
            raise SystemExit(f"no GPU has {need / GiB:.1f} GiB free for the native Nemotron engine")
        return Choice("llama", f"the native engine needs {need / GiB:.1f} GiB free on one GPU")
    best = max(fits, key=lambda g: (g.bandwidth_gbs, "4090" in g.name, g.free_mb))
    return Choice("native", f"{m.arch} is supported natively and fits on {best.name}", gpu=best.index, gpu_name=best.name,
                  ctx=asked if asked > 0 else 0,
                  notes=["context: as many tokens as fit in the card's free memory, set by the engine at load" if asked <= 0 else
                         f"context {asked} if it fits, else what fits"])


def choose(model: str, ctx: int = 0, gpu: int | None = None, backend: str | None = None) -> Choice:
    m = gguf_meta.read(model)
    if m.arch == "qwen4exp":
        return choose_q4(m, model, ctx, gpu, backend)
    if m.arch == "gemma4":
        return choose_g4(m, model, ctx, gpu, backend)
    if m.arch == "nemotron_h_moe":
        return choose_nemo(m, model, ctx, gpu, backend)
    size = Path(model).stat().st_size
    why_not = native_support(m)
    if backend == "llama" or (backend is None and why_not):
        return Choice("llama", why_not or "requested")
    if backend == "native" and why_not:
        raise SystemExit(f"native engine cannot run this model: {why_not}")
    gpus = detect_gpus()
    per_tok = KV_BYTES_PER_TOKEN[m.arch](m)
    min_ctx = ctx or 4096
    need = size + 1.9 * GiB + per_tok * min_ctx
    fits = [g for g in gpus if g.free_mb * 1024 ** 2 >= need and (gpu is None or g.index == gpu)]
    if not fits:
        if backend == "native":
            raise SystemExit(f"no GPU has {need / GiB:.1f} GiB free for the native engine")
        return Choice("llama", f"model needs {need / GiB:.1f} GiB on one GPU; spilling across devices instead")
    best = max(fits, key=lambda g: (g.bandwidth_gbs, g.free_mb))
    room = best.free_mb * 1024 ** 2 - size - 2.5 * GiB   # 1.8 GiB engine buffers + ~0.7 GiB CUDA context
    auto_ctx = int(min(room / per_tok, int(m.a("context_length", 262144)), 131072)) // 256 * 256
    c = Choice("native", f"{m.arch} is supported natively and fits on {best.name} "
                         f"({best.bandwidth_gbs:.0f} GB/s, the fastest GPU with room)",
               gpu=best.index, gpu_name=best.name, ctx=ctx or auto_ctx)
    if not ctx:
        c.notes.append(f"context sized to free VRAM by the engine at load (about {c.ctx} tokens, "
                       f"{per_tok * c.ctx / GiB:.2f} GiB of KV cache)")
    return c
