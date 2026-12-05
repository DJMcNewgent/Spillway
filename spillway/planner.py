"""Placement planner: decide where every tensor lives, pick context/KV, and predict speed.

Strategy
--------
Everything fits      -> all on GPU (on the fewest GPUs that hold it; splitting adds latency).

MoE, too big         -> "core" (attention, norms, router, shared experts, KV cache, output head)
                        on GPU for every layer, because it runs on every token. Then the experts:
                          cache  : all experts in RAM + llama.cpp's GPU expert cache in the
                                   leftover VRAM (--moe-cache-mib). Hot experts live on GPU,
                                   chosen at runtime. Usually the fastest decode.
                          static : leftover VRAM filled with whole expert tensors (per tensor,
                                   so no space is wasted). Best prompt processing.
                          mixed  : a bit of both.
                        If even the core does not fit, offload as many layer cores as fit.

Dense, too big       -> two options, estimated and the better one chosen:
                          layers : whole layers on GPU, the rest on CPU (classic -ngl)
                          ffn    : attention + KV for EVERY layer on GPU, FFN weights fill
                                   the leftover VRAM, remaining FFNs on CPU. Avoids slow CPU
                                   attention, which matters at long context.

No GPU               -> CPU only, threads matched to the memory system.

Context and KV cache type are chosen by their actual cost: the planner keeps growing the
context while the predicted decode speed stays within a few percent of the short-context speed,
and quantizes the KV cache (q8_0) when that buys context or speed. Hybrid, sliding-window and
MLA models have small caches, so they automatically get long contexts.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field

from .hardware import Hardware, GPU
from .model import ModelInfo, Tensor

MB = 1024 ** 2
GB = 1024 ** 3


@dataclass
class PlanOptions:
    ctx: int | None = None            # None = auto
    kv_type: str = "auto"             # auto | f16 | q8_0 | q4_0 ...
    ctx_priority: str = "balanced"    # speed | balanced | context
    max_auto_ctx: int = 131072
    assume_empty: bool = False        # plan with total VRAM, ignoring what other apps use
    reserve_mb: int = 0               # extra safety margin per GPU
    ubatch: int | None = None
    batch: int | None = None
    threads: int | None = None
    vram_scale: float = 1.0           # tuner uses <1.0 to back off after an OOM
    gpu_set: list[int] | None = None  # explicit GPU indices; None = let the planner choose
    expert_mode: str = "auto"         # auto | cache | static | mixed   (MoE)
    dense_mode: str = "auto"          # auto | layers | ffn             (dense)
    split_mode: str = "layer"         # layer | row | tensor (multi-GPU, full fit only)
    cpu_share: float = 0.0            # --moe-cache-cpu-share
    spec: dict | None = None          # speculative decoding config (see spec.py)
    mmproj: str | None = None         # image projector to load with the model
    mmproj_mb: float = 0.0            # VRAM it needs (file size plus working room)
    parallel: int = 1
    prio: int = 2
    objective: str = "decode"         # decode | balanced | prefill
    native_fit: bool = False          # let llama.cpp's --fit place things (baseline)
    load_mode: str | None = None      # force none | mmap (tuner); None = planner decides
    cache_frac: float = 0.35          # mixed mode: share of all expert bytes given to the GPU expert cache
    pin: bool = True                  # pin CPU threads to physical cores (--cpu-strict) at high priority


@dataclass
class DevicePlan:
    gpu: GPU
    budget_mb: float
    reserve_mb: float
    layers: list[int] = field(default_factory=list)
    weights_mb: float = 0.0
    kv_mb: float = 0.0
    spill_mb: float = 0.0
    cache_mb: float = 0.0
    draft_mb: float = 0.0

    @property
    def name(self) -> str:
        return f"GPU{self.gpu.index} {self.gpu.name}"[:28]

    @property
    def used_mb(self) -> float:
        return self.weights_mb + self.kv_mb + self.spill_mb + self.cache_mb + self.draft_mb + self.reserve_mb


@dataclass
class Plan:
    model: ModelInfo
    hw: Hardware
    strategy: str
    settings: dict
    devices: list[DevicePlan]
    cpu_weights_mb: float
    cpu_kv_mb: float
    cpu_spill_mb: float
    ram_need_mb: float
    est_tps: float
    est_breakdown: dict
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        m, s = self.model, self.settings
        spill = "experts" if m.is_moe else "FFN"
        L = [f"Strategy: {self.strategy}   context: {s['ctx']} tokens   KV cache: {s['ctk']}"
             + (f"   split: {s['split_mode']}" if s.get("split_mode") not in (None, "layer") else "")]
        for d in self.devices:
            rng = f"layers {d.layers[0]}-{d.layers[-1]}" if d.layers else "no layers"
            extra = ""
            if d.cache_mb:
                extra += f"  cache {d.cache_mb/1024:5.2f} GB"
            if d.draft_mb:
                extra += f"  draft {d.draft_mb/1024:4.2f} GB"
            L.append(f"  {d.name:<28} {rng:<15} core {d.weights_mb/1024:6.2f} GB  {spill} {d.spill_mb/1024:6.2f} GB"
                     f"  KV {d.kv_mb/1024:5.2f} GB{extra}  reserve {d.reserve_mb/1024:4.2f}"
                     f"  = {d.used_mb/1024:5.2f} / {d.budget_mb/1024:.2f} GB")
        L.append(f"  {'CPU / system RAM':<28} {'':<15} core {self.cpu_weights_mb/1024:6.2f} GB  "
                 f"{spill} {self.cpu_spill_mb/1024:6.2f} GB  KV {self.cpu_kv_mb/1024:5.2f} GB"
                 f"  = needs ~{self.ram_need_mb/1024:.0f} GB of {self.hw.memory.total_mb/1024:.0f} GB")
        tail = f"  threads: {s['threads']}   batch/ubatch: {s['batch']}/{s['ubatch']}   load: {s['load_mode']}"
        if s.get("moe_cache_mib"):
            tail += f"   expert cache: {s['moe_cache_mib']/1024:.1f} GB (~{self.est_breakdown.get('hit', 0)*100:.0f}% hit est.)"
        L.append(tail)
        sp = s.get("spec")
        if sp and sp.get("types"):
            L.append(f"  speculative decoding: {', '.join(sp['types'])}"
                     + (f" (n_max {sp['n_max']})" if sp.get("n_max") else "")
                     + (f", draft {sp['draft']}" if sp.get("draft") else ""))
        b = self.est_breakdown
        L.append(f"Estimated decode speed: ~{self.est_tps:.0f} tok/s before speculative decoding  "
                 f"(GPU {b['gpu_ms']:.1f} ms + CPU {b['cpu_ms']:.1f} ms + overhead {b['overhead_ms']:.1f} ms per token)")
        for n in self.notes:
            L.append(f"note: {n}")
        for w in self.warnings:
            L.append(f"warning: {w}")
        return "\n".join(L)


# ------------------------------------------------------------------ helpers
def _compute_buffer_mb(m: ModelInfo, ubatch: int, holds_output: bool) -> float:
    """Rough llama.cpp compute buffer: activations scale with ubatch*n_embd, logits with ubatch*vocab."""
    act = ubatch * m.n_embd * 4 * 10
    logits = ubatch * m.n_vocab * 4 if holds_output else 0
    if m.is_moe:
        act += ubatch * m.n_expert_used * m.n_embd * 4 * 3
    return (act + logits) / MB + 256


def _ordered(gpus: list[GPU]) -> list[GPU]:
    """Display GPU first, so the output head and logits buffer land on a GPU without a desktop."""
    return sorted(gpus, key=lambda g: (not g.display, g.index))


def _device_names(gpus: list[GPU], caps: dict) -> list[str]:
    """Map our GPUs to llama.cpp device names (CUDA0, Vulkan1, ...)."""
    names = [g.backend_name for g in gpus]
    devs = caps.get("devices") or []
    if not devs or all(n in {d["name"] for d in devs} for n in names):
        return names
    # e.g. a Vulkan build on NVIDIA: match by description and size, in order
    out, used = [], set()
    for g in gpus:
        cand = [d for d in devs if d["name"] not in used and
                (g.name.lower() in d["desc"].lower() or d["desc"].lower() in g.name.lower())
                and abs(d["total_mb"] - g.total_mb) < 1024]
        if not cand:
            return names
        used.add(cand[0]["name"])
        out.append(cand[0]["name"])
    return out


def _split_proportional(layers: list[int], cost, devs: list[DevicePlan], extra_last: float = 0.0) -> bool:
    """Contiguous layer ranges per device, each device's share of cost proportional to its free space."""
    for d in devs:
        d.layers = []
    space = [max(0.0, d.budget_mb - d.reserve_mb - d.draft_mb) for d in devs]
    space[-1] -= extra_last
    total_space = sum(space)
    total_cost = sum(cost(i) for i in layers)
    if total_cost > total_space or total_space <= 0:
        return False
    gi, acc = 0, 0.0
    target = [s / total_space * total_cost for s in space]
    for i in layers:
        c = cost(i)
        while gi < len(devs) - 1 and (acc + c > space[gi] or acc + c / 2 > target[gi]):
            gi, acc = gi + 1, 0.0
        if acc + c > space[gi]:
            return False
        devs[gi].layers.append(i)
        acc += c
    return True


def _split_greedy(layers: list[int], cost, devs: list[DevicePlan]) -> list[int]:
    """Offload the LAST k layers (what llama.cpp's -ngl does), largest k that fits."""
    space = [max(0.0, d.budget_mb - d.reserve_mb - d.draft_mb) for d in devs]
    k, acc = 0, 0.0
    for i in reversed(layers):
        if acc + cost(i) > sum(space):
            break
        acc += cost(i)
        k += 1
    while k > 0:
        for d in devs:
            d.layers = []
        gi, acc, ok = 0, 0.0, True
        for i in layers[len(layers) - k:]:
            while gi < len(devs) - 1 and acc + cost(i) > space[gi]:
                gi, acc = gi + 1, 0.0
            if acc + cost(i) > space[gi]:
                ok = False
                break
            devs[gi].layers.append(i)
            acc += cost(i)
        if ok:
            return [i for d in devs for i in d.layers]
        k -= 1
    for d in devs:
        d.layers = []
    return []


def _ot_rules(cpu_tensors: list[Tensor], kind: str) -> list[str]:
    """--override-tensor rules that pin the given spill tensors to CPU, grouped by tensor type."""
    by_type: dict[str, set[int]] = {}
    for t in cpu_tensors:
        by_type.setdefault(t.ttype, set()).add(t.layer)
    rules = []
    for typ, layers in sorted(by_type.items()):
        alt = "|".join(str(x) for x in sorted(layers))
        suffix = rf"ffn_{typ}_exps\." if kind == "expert" else rf"ffn_{typ}\.weight"
        rules.append(rf"blk\.({alt})\.{suffix}=CPU")
    return rules


def _hit_rate(cache_bytes: float, cpu_expert_bytes: float) -> float:
    """Expert routing is skewed, so a cache holding a fraction c of experts serves far more than c."""
    if cache_bytes <= 0 or cpu_expert_bytes <= 0:
        return 0.0
    return min(0.97, (cache_bytes / cpu_expert_bytes) ** 0.2)


# ------------------------------------------------------------------ one placement
def _place(m: ModelInfo, hw: Hardware, gpus: list[GPU], opts: PlanOptions, caps: dict,
           ctx: int, kv: str, mode: str) -> Plan:
    """Place tensors for a fixed GPU set, context, KV type and mode (expert or dense mode)."""
    n = m.n_layer
    layers = list(range(n))
    total_vram = sum((g.total_mb if opts.assume_empty else g.free_mb) for g in gpus) * opts.vram_scale
    spills = (m.total_bytes - sum(t.nbytes for t in m.lazy_tensors)) / MB > total_vram * 0.9
    # MoE that spills: a big ubatch speeds up prompt processing but its compute buffer takes VRAM from
    # experts; measured on Qwen3.8 (FLE-IQ3_M): ubatch 512 decoded 12% faster than 2048. So 512 unless
    # the objective is prefill.
    ubatch = opts.ubatch or (2048 if (m.is_moe and spills and total_vram >= 12 * 1024
                                      and opts.objective in ("prefill", "balanced")) else 512)
    batch = opts.batch or max(2048, ubatch * 2)
    warnings: list[str] = []
    notes: list[str] = []

    devs: list[DevicePlan] = []
    for i, g in enumerate(gpus):
        avail = (g.total_mb if opts.assume_empty else g.free_mb) * opts.vram_scale
        reserve = 450 + opts.reserve_mb + (900 if g.display else 0)
        reserve += _compute_buffer_mb(m, ubatch, holds_output=(i == len(gpus) - 1))
        if m.has_mtp and opts.spec and "draft-mtp" in opts.spec.get("types", []) and i == len(gpus) - 1:
            # the MTP context gets its own compute buffer, dominated by logits (ubatch x vocab, f32)
            reserve += ubatch * m.n_vocab * 4 / MB + 300
        devs.append(DevicePlan(gpu=g, budget_mb=avail, reserve_mb=reserve))

    # speculative draft model: on an unused GPU if there is one, else on the roomiest GPU in the plan
    spec = copy.deepcopy(opts.spec) if opts.spec else None
    if spec and spec.get("draft"):
        # weights + KV + its own compute buffer, which holds ubatch x vocab f32 logits (2 GB for a
        # 248k vocabulary at ubatch 2048 - measured on Qwen3.8 + DFlash2)
        draft_ub = 512 if caps.get("spec_draft_ubatch") else ubatch
        draft_mb = spec.get("draft_size", 0) / MB * 1.15 + 400 + draft_ub * m.n_vocab * 4 / MB
        spare = [g for g in hw.gpus if g.index not in {x.index for x in gpus}
                 and g.free_mb * opts.vram_scale > draft_mb + 600]
        if spare:
            spec["dev_draft"] = _device_names([spare[0]], caps)[0]
            notes.append(f"Draft model runs on the otherwise unused GPU{spare[0].index}.")
            if devs:
                # the draft context's compute buffer still lands on the GPU holding the output layer
                devs[-1].reserve_mb += draft_ub * m.n_vocab * 4 / MB + 256
        elif devs:
            # the draft context's compute buffer lands on the GPU that holds the output layer (the last
            # one), so keep the whole draft there (measured: OOM on CUDA1 with the draft set to CUDA0)
            d = devs[-1]
            d.draft_mb = draft_mb
            spec["dev_draft"] = _device_names([d.gpu], caps)[0]

    # image projector: on a GPU the model does not use if one has room (next to a draft model there, if any),
    # else on the first GPU of the plan
    mm_dev = None
    if opts.mmproj and devs:
        in_plan = {x.index for x in gpus}
        draft_there = {}
        if spec and spec.get("draft") and spec.get("dev_draft"):
            for g in hw.gpus:
                if g.index not in in_plan and _device_names([g], caps)[0] == spec["dev_draft"]:
                    draft_there[g.index] = spec.get("draft_size", 0) / MB * 1.15 + 400 + 512 * m.n_vocab * 4 / MB
        spare = [g for g in hw.gpus if g.index not in in_plan and caps.get("mmproj_device")
                 and g.free_mb * opts.vram_scale > opts.mmproj_mb + draft_there.get(g.index, 0) + 1024]
        if spare:
            mm_dev = _device_names([spare[0]], caps)[0]
            notes.append(f"Image projector runs on the otherwise unused GPU{spare[0].index}.")
        else:
            devs[0].reserve_mb += opts.mmproj_mb
            mm_dev = _device_names([devs[0].gpu], caps)[0]

    out_mb = (m.bytes_of("output") + m.bytes_of("other")) / MB
    lazy_mb = sum(t.nbytes for t in m.lazy_tensors) / MB
    embed_mb = m.bytes_of("embed") / MB - lazy_mb
    spill_kind = m.spill_kind
    spill_tensors = [t for t in m.tensors if t.kind == spill_kind]
    core_kinds = tuple(k for k in ("layer", "shared", "expert", "ffn") if k != spill_kind)

    def full_cost(i):
        return (m.layer_bytes(i) + m.kv_bytes(ctx, kv, [i], ubatch)) / MB

    def core_cost(i):
        return (m.layer_bytes(i, core_kinds) + m.kv_bytes(ctx, kv, [i], ubatch)) / MB

    gpu_layers: set[int] = set()
    on_gpu: set[str] = set()          # names of spill tensors kept in VRAM
    output_on_gpu = False
    strategy = "cpu-only"
    cache_total = 0.0

    if devs:
        if _split_proportional(layers, full_cost, devs, extra_last=out_mb):
            strategy = "full-gpu"
            gpu_layers, output_on_gpu = set(layers), True
            on_gpu = {t.name for t in spill_tensors}
        elif spill_tensors and mode != "layers" and _split_proportional(layers, core_cost, devs, extra_last=out_mb):
            gpu_layers, output_on_gpu = set(layers), True
            leftover = []
            for di, d in enumerate(devs):
                used = sum(core_cost(i) for i in d.layers) + (out_mb if di == len(devs) - 1 else 0)
                leftover.append(max(0.0, d.budget_mb - d.reserve_mb - d.draft_mb - used))
            use_cache = bool(m.is_moe and caps.get("moe_cache") and mode in ("cache", "mixed"))
            if use_cache:
                # the cache is split across GPUs like the layers (-ts), so the tightest GPU limits it
                frac = [len(d.layers) / n for d in devs]
                usable = min((lo / f for lo, f in zip(leftover, frac) if f > 0), default=0)
                expert_total = m.bytes_of("expert") / MB
                if mode == "cache":
                    cache_total = min(usable * 0.97, expert_total)
                else:   # mixed: ~10% of experts as cache, the rest of VRAM as static experts
                    cache_total = min(opts.cache_frac * expert_total, usable * 0.9)
                # llama.cpp refuses a cache that cannot hold the experts of one token, and a cache of
                # barely one token would be useless anyway (small cards with a drafter and projector)
                one_token = expert_total * m.n_expert_used / max(1, m.n_expert)
                if cache_total < 2.5 * one_token:
                    cache_total, use_cache = 0.0, False
                for d, f in zip(devs, frac):
                    d.cache_mb = cache_total * f
            if not (use_cache and mode == "cache"):
                for di, d in enumerate(devs):
                    free = leftover[di] - d.cache_mb
                    mine = sorted((t for t in spill_tensors if t.layer in d.layers),
                                  key=lambda t: (-t.layer, t.name))     # deepest layers first
                    for t in mine:                                      # first fit, per tensor
                        sz = t.nbytes / MB
                        if sz <= free:
                            free -= sz
                            on_gpu.add(t.name)
            if m.is_moe:
                strategy = {"cache": "moe-cache", "mixed": "moe-mixed"}[mode] if use_cache else "moe-static"
            else:
                strategy = "dense-ffn-split"
        else:
            cost = core_cost if m.is_moe else full_cost
            off = _split_greedy(layers, cost, devs)
            gpu_layers = set(off)
            if off:
                strategy = "moe-hybrid" if m.is_moe else "dense-layers"
                if not m.is_moe:
                    on_gpu = {t.name for t in spill_tensors if t.layer in gpu_layers}
            if m.is_moe and off:
                warnings.append("Even attention + shared weights do not fit in VRAM, so all experts run "
                                "on CPU. A smaller quant or shorter context would be much faster.")

    # ---------------- llama.cpp settings
    settings = dict(ctx=ctx, ctk=kv, ctv=kv, ngl=0, ts=None, ot=[], threads=1,
                    threads_batch=hw.cpu.physical_cores, batch=batch, ubatch=ubatch,
                    numa=hw.cpu.numa_nodes > 1, load_mode="auto", devices=None, split_mode="layer",
                    moe_cache_mib=0, moe_cache_cpu_share=0.0, spec=spec, parallel=opts.parallel,
                    prio=opts.prio, cache_ram=None, native_fit=opts.native_fit, env={}, mode=mode,
                    cpu_mask=None)
    if hw.gpus and hw.gpus[0].vendor == "nvidia":
        # nvidia-smi numbers GPUs by PCI bus, CUDA defaults to "fastest first". Pin PCI order so our
        # indices and llama.cpp's CUDA0/CUDA1 names refer to the same cards.
        settings["env"]["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpus:
        settings["devices"] = _device_names(gpus, caps)
    elif hw.gpus:
        settings["devices"] = ["none"]
    settings["ngl"] = 999 if output_on_gpu else len(gpu_layers)
    if len(devs) > 1 and gpu_layers:
        counts = [len(d.layers) for d in devs]
        if output_on_gpu:
            counts[-1] += 1        # llama.cpp counts the output layer in the split
        settings["ts"] = ",".join(str(c) for c in counts)
    if strategy == "full-gpu" and len(devs) > 1 and opts.split_mode in caps.get("split_modes", []):
        settings["split_mode"] = opts.split_mode
    cpu_spill = [t for t in spill_tensors if t.layer in gpu_layers and t.name not in on_gpu]
    if cpu_spill:
        if m.is_moe and strategy in ("moe-cache", "moe-hybrid"):
            settings["ot"] = [r"\.ffn_(up|down|gate|gate_up)_exps\.=CPU"]
        else:
            settings["ot"] = _ot_rules(cpu_spill, spill_kind)
    if cache_total > 0:
        settings["moe_cache_mib"] = int(cache_total)
        settings["moe_cache_cpu_share"] = opts.cpu_share

    # ---------------- accounting
    cpu_weights = embed_mb + (0 if output_on_gpu else out_mb)
    cpu_spill_mb = cpu_kv = 0.0
    cpu_active = 0.0 if output_on_gpu else out_mb * MB
    gpu_active = [0.0] * len(devs)
    af = m.active_fraction if m.is_moe else 1.0
    # Attention reads the KV cache of the current conversation, not the configured maximum, so speed
    # is estimated at a typical depth; a bigger -c only costs the VRAM it takes from weights.
    depth = min(ctx, 4096)
    for di, d in enumerate(devs):
        for i in d.layers:
            core_b = m.layer_bytes(i, core_kinds)
            d.weights_mb += core_b / MB
            d.kv_mb += m.kv_bytes(ctx, kv, [i], ubatch) / MB
            gpu_active[di] += core_b + m.kv_bytes(depth, kv, [i], ubatch)
            for t in spill_tensors:
                if t.layer == i and t.name in on_gpu:
                    d.spill_mb += t.nbytes / MB
                    gpu_active[di] += t.nbytes * af
        if di == len(devs) - 1 and output_on_gpu:
            d.weights_mb += out_mb
            gpu_active[di] += out_mb * MB
    for i in layers:
        if i in gpu_layers:
            continue
        core_b = m.layer_bytes(i, core_kinds)
        cpu_weights += core_b / MB
        cpu_kv += m.kv_bytes(ctx, kv, [i], ubatch) / MB
        cpu_active += core_b + m.kv_bytes(depth, kv, [i], ubatch)
    cpu_expert_active = 0.0
    for t in spill_tensors:
        if t.name not in on_gpu:
            cpu_spill_mb += t.nbytes / MB
            cpu_expert_active += t.nbytes * af
    hit = _hit_rate(cache_total * MB, cpu_spill_mb * MB)
    cache_active = cpu_expert_active * hit
    cpu_active += cpu_expert_active - cache_active

    # ---------------- threads
    phys = hw.cpu.physical_cores
    if opts.threads:
        threads = opts.threads
    elif cpu_active <= 0:
        threads = min(8, phys)        # GPU does the work; a few threads just feed it
    else:
        # CPU-side expert work is memory-bandwidth bound and latency sensitive: past ~16 pinned cores more
        # threads only add sync cost (measured on a 32-core Threadripper: 16 pinned > 24 pinned > 32;
        # FLE found the same on a 16-core chip). The tuner also tries 24 and all cores.
        threads = max(1, min(phys, 16))
    settings["threads"] = threads
    if opts.pin and cpu_active > 0:
        from .hardware import physical_core_cpus, cpu_mask
        cpus = physical_core_cpus(threads, hw.cpu.logical_cores, hw.cpu.physical_cores)
        settings["cpu_mask"] = cpu_mask(cpus)

    # ---------------- speed estimate
    gpu_ms = sum(b / (d.gpu.bandwidth_gbs * 1e9 * 0.75) * 1e3 for d, b in zip(devs, gpu_active))
    if cache_active and devs:
        avg_bw = sum(d.gpu.bandwidth_gbs for d in devs) / len(devs)
        gpu_ms += cache_active / (avg_bw * 1e9 * 0.6) * 1e3
    cpu_ms = 0.0
    if cpu_active > 0:
        per_core = 10.0 if hw.cpu.avx512 else (7.0 if hw.cpu.avx2 else 2.0)   # GB/s of weights per core
        eff_bw = min(hw.memory.bandwidth_gbs, threads * per_core)
        cpu_ms = cpu_active / (eff_bw * 1e9) * 1e3
    layers_with_cpu_spill = len({t.layer for t in cpu_spill})
    n_splits = 2 * layers_with_cpu_spill + (2 if (gpu_layers and len(gpu_layers) < n) else 0)
    overhead_ms = 0.02 * n + 0.08 * n_splits + (0.3 if len(devs) > 1 else 0) + (0.02 * n if cache_total else 0)
    total = gpu_ms + cpu_ms + overhead_ms
    est = 1000.0 / total if total > 0 else 0.0

    # ---------------- RAM, load mode, prompt cache
    ram_need = cpu_weights + cpu_spill_mb + cpu_kv + 2048
    avail = hw.memory.available_mb
    can_load = caps.get("load_mode") or caps.get("no_mmap")
    cpu_side = cpu_weights + cpu_spill_mb
    # Plan with what is free right now, not with what the machine has in total. On Windows the
    # memory on the GPUs is also charged against the commit limit (RAM + page file).
    commit = getattr(hw.memory, "commit_free_mb", None)
    gpu_commit = sum(d.used_mb - d.reserve_mb for d in devs) if commit is not None and not hw.unified_memory else 0.0
    copy_fits = (ram_need + 4096) <= avail and (commit is None or ram_need + gpu_commit + 4096 <= commit)
    if cpu_side > 1024 and can_load and not copy_fits and not opts.load_mode \
            and (ram_need + lazy_mb + 4096) <= hw.memory.total_mb * 0.97:
        settings["load_mode"] = "mmap"
        if (ram_need + 4096) > avail:
            notes.append(f"Only {avail/1024:.0f} GB of RAM is free right now, so the weights are read from disk "
                         f"on demand. With ~{(ram_need + 4096)/1024:.0f} GB free they load into RAM, which is "
                         f"faster (close other apps, then run `spillway tune`).")
        else:
            notes.append(f"Windows can promise only {commit/1024:.0f} GB more memory right now (GPU memory counts "
                         f"too) and loading the weights into RAM needs ~{(ram_need + gpu_commit + 4096)/1024:.0f} GB, "
                         f"so they are read from disk on demand. Closing other apps or a larger page file makes "
                         f"this faster (then run `spillway tune`).")
    elif cpu_side > 1024 and can_load and (ram_need + lazy_mb + 4096) <= hw.memory.total_mb * 0.97:
        # Weights the CPU computes on are much faster when copied into RAM: no page faults, and llama.cpp
        # can repack them for AVX-512 kernels (measured 2x decode on Qwen3.8 vs mmap). A huge lookup
        # table can only stay on disk under mmap, so it then lives in RAM too; only do this when it fits.
        settings["load_mode"] = "none"
        if lazy_mb:
            notes.append(f"Weights load into RAM, including the {lazy_mb/1024:.0f} GB lookup table "
                         f"(needs ~{(ram_need + lazy_mb)/1024:.0f} GB free; close other apps).")
            ram_need += lazy_mb
    elif lazy_mb:
        settings["load_mode"] = "mmap"     # keeps the huge lookup table on disk, read on demand
        notes.append(f"{lazy_mb/1024:.0f} GB lookup table is read on demand (mmap kept on); more RAM would "
                     f"allow loading weights into RAM, which is much faster.")
    if hw.unified_memory:
        pass
    elif ram_need > hw.memory.total_mb * 0.92:
        warnings.append(f"Needs ~{ram_need/1024:.0f} GB of system RAM but you have {hw.memory.total_mb/1024:.0f} GB. "
                        f"Weights will stream from disk (very slow). Use a smaller quant.")
    elif ram_need > avail:
        warnings.append(f"Needs ~{ram_need/1024:.0f} GB of RAM, only {avail/1024:.0f} GB free right now. "
                        f"Close other apps first (or it will page to disk).")
    if opts.load_mode:
        settings["load_mode"] = opts.load_mode
    if commit is not None and not hw.unified_memory:
        need_commit = gpu_commit + cpu_kv + 2048 + (cpu_side if settings.get("load_mode") == "none" else 0)
        if need_commit > commit:
            warnings.append(f"Windows can promise only {commit/1024:.0f} GB more memory right now and this plan "
                            f"needs ~{need_commit/1024:.0f} GB. Close other apps, or let Windows manage a "
                            f"larger page file.")
    headroom = avail - ram_need
    if headroom < 10 * 1024 and caps.get("cache_ram"):
        settings["cache_ram"] = max(0, int(headroom * 0.4))

    if strategy in ("dense-layers", "cpu-only") and cpu_weights > 4096 and not m.is_moe:
        warnings.append("Dense model spilling to CPU: every token reads all CPU-side weights, so speed is "
                        "limited by RAM bandwidth. An MoE model of similar quality would run much faster.")
    if hw.cpu.numa_nodes > 1:
        notes.append("Multiple NUMA nodes detected: using --numa distribute.")

    settings["mmproj"] = opts.mmproj
    settings["mmproj_dev"] = mm_dev
    return Plan(model=m, hw=hw, strategy=strategy, settings=settings, devices=devs,
                cpu_weights_mb=cpu_weights, cpu_kv_mb=cpu_kv, cpu_spill_mb=cpu_spill_mb, ram_need_mb=ram_need,
                est_tps=est, est_breakdown={"gpu_ms": gpu_ms, "cpu_ms": cpu_ms, "overhead_ms": overhead_ms,
                                            "hit": hit},
                warnings=warnings, notes=notes)


# ------------------------------------------------------------------ search
def _modes(m: ModelInfo, opts: PlanOptions, caps: dict) -> list[str]:
    if m.is_moe:
        if opts.expert_mode != "auto":
            return [opts.expert_mode]
        if not caps.get("moe_cache"):
            return ["static"]
        # measured on Qwen3.8 (FLE-IQ3_M): mixed with ~35% of experts as cache decodes as fast as
        # cache-only (99.5 vs 93.2 tok/s, within noise) with better prompt processing
        return ["mixed"]
    if opts.dense_mode != "auto":
        return [opts.dense_mode]
    return ["ffn", "layers"]


def _gpu_sets(hw: Hardware, opts: PlanOptions) -> list[list[GPU]]:
    gpus = _ordered(hw.gpus)
    if opts.gpu_set is not None:
        return [[g for g in gpus if g.index in opts.gpu_set]]
    sets = [gpus]
    if len(gpus) > 1:
        sets += [[g] for g in sorted(gpus, key=lambda g: (g.display, -g.bandwidth_gbs))]
    return sets


def _ctx_ladder(m: ModelInfo, opts: PlanOptions) -> list[int]:
    top = min(m.n_ctx_train, opts.max_auto_ctx)
    lad = [c for c in (4096, 8192, 16384, 32768, 65536, 131072, 262144) if c <= top]
    return lad or [min(4096, m.n_ctx_train)]


def plan(m: ModelInfo, hw: Hardware, opts: PlanOptions | None = None, caps: dict | None = None) -> Plan:
    from .llama import default_caps
    opts = opts or PlanOptions()
    caps = caps or default_caps()
    allowed = set(caps.get("kv_types") or ["f16", "q8_0"])
    if opts.kv_type != "auto":
        kvs = [opts.kv_type]
    else:
        kvs = [k for k in ("f16", "q8_0") if k in allowed] or ["f16"]
        total_vram = sum(g.free_mb for g in hw.gpus)
        if m.is_moe and m.total_bytes / MB > total_vram and "q8_0" in allowed:
            kvs = ["q8_0"]      # every MB of KV saved becomes expert cache (measured +6% decode on Qwen3.8)
    modes = _modes(m, opts, caps)
    sets = _gpu_sets(hw, opts) if hw.gpus else [[]]
    ladder = [opts.ctx] if opts.ctx else _ctx_ladder(m, opts)

    results: list[tuple[int, str, Plan]] = []
    for gs, mode, kv, ctx in itertools.product(sets, modes, kvs, ladder):
        results.append((ctx, kv, _place(m, hw, gs, opts, caps, ctx, kv, mode)))

    base_ram = min(p.ram_need_mb for _, _, p in results)

    def ok(c: int, p: Plan) -> bool:
        if p.est_tps <= 0 or any(d.used_mb > d.budget_mb + 1 for d in p.devices):
            return False
        # a longer context must not push the CPU side past physical RAM (weights alone may already)
        limit = max(hw.memory.total_mb * 0.92, base_ram + 1024)
        return hw.unified_memory or p.ram_need_mb <= limit

    results = [r for r in results if ok(r[0], r[2])]
    if not results:
        return _place(m, hw, [], opts, caps, ladder[0], kvs[0], modes[0])

    def better(a: Plan, b: Plan) -> bool:
        """a beats b: faster by >3%, or about equal and (in this order) everything on the GPUs, at least
        768 MB to spare on every GPU (drafting and long prompts need working room), fewer GPUs, f16 KV."""
        if a.est_tps > b.est_tps * 1.03:
            return True
        if a.est_tps < b.est_tps * 0.97:
            return False

        def key(p: Plan):
            tight = any(d.budget_mb - d.used_mb < 768 for d in p.devices)
            return (p.strategy != "full-gpu", tight, len(p.devices), p.settings["ctk"] != "f16", -p.est_tps)
        return key(a) < key(b)

    if opts.ctx:
        best = None
        for _, _, p in results:
            if best is None or better(p, best):
                best = p
        return best

    # Auto context: largest context whose speed stays within budget of the short-context speed.
    factor = {"speed": 0.98, "balanced": 0.95, "context": 0.80}.get(opts.ctx_priority, 0.95)
    smallest = min(c for c, _, _ in results)
    base = max(p.est_tps for c, _, p in results if c == smallest)
    pick = None
    for c, kv, p in results:
        if p.est_tps < factor * base:
            continue
        if pick is None or c > pick[0] or (c == pick[0] and better(p, pick[2])):
            pick = (c, kv, p)
    # balanced: guarantee a usable 16k context if it costs less than 15%
    if opts.ctx_priority == "balanced" and pick[0] < 16384:
        alt = [(c, kv, p) for c, kv, p in results if c == 16384 and p.est_tps >= 0.85 * base]
        if alt:
            pick = max(alt, key=lambda r: r[2].est_tps)
    chosen = pick[2]
    if chosen.settings["ctx"] < min(m.n_ctx_train, opts.max_auto_ctx):
        chosen.notes.append(f"Context {chosen.settings['ctx']} keeps speed within "
                            f"{(1-factor)*100:.0f}% of the maximum; use --ctx or --ctx-priority context for more.")
    if chosen.settings["ctk"] != "f16":
        chosen.notes.append("KV cache quantized to q8_0 (near lossless) to fit more context or weights in VRAM.")
    return chosen
