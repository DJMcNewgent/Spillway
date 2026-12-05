"""Hardware detection: GPUs, CPU (cores, ISA, cache) and system RAM (size, bandwidth)."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

MB = 1024 ** 2
GB = 1024 ** 3
from .paths import ROOT as _ROOT  # noqa: E402
HW_CACHE = _ROOT / "profiles" / "hardware_cache.json"

# Approximate memory bandwidth (GB/s) by GPU name fragment. Order matters: first match wins.
GPU_BANDWIDTH = [
    ("5090", 1792), ("5080", 960), ("5070 ti", 896), ("5070", 672), ("5060 ti", 448), ("5060", 448),
    ("4090", 1008), ("4080 super", 736), ("4080", 717), ("4070 ti super", 672), ("4070 ti", 504),
    ("4070 super", 504), ("4070", 504), ("4060 ti", 288), ("4060", 272),
    ("3090 ti", 1008), ("3090", 936), ("3080 ti", 912), ("3080", 760), ("3070 ti", 608),
    ("3070", 448), ("3060 ti", 448), ("3060", 360), ("3050", 224),
    ("2080 ti", 616), ("2080", 448), ("2070", 448), ("2060", 336), ("1080 ti", 484), ("1080", 320),
    ("titan rtx", 672), ("rtx pro 6000", 1792), ("rtx pro 5000", 1344), ("rtx pro 4500", 896),
    ("rtx pro 4000", 672), ("a6000", 768), ("6000 ada", 960), ("a5000", 768), ("a4000", 448),
    ("l40", 864), ("a100", 1935), ("h100", 3350), ("h200", 4800), ("b200", 8000), ("v100", 900),
    ("p40", 347), ("p100", 732), ("t4", 320),
    ("7900 xtx", 960), ("7900 xt", 800), ("7900 gre", 576), ("7800 xt", 624), ("7700 xt", 432),
    ("9070 xt", 640), ("9070", 640), ("6900 xt", 512), ("6800 xt", 512), ("mi300", 5300),
    ("mi250", 3200), ("mi100", 1228),
]


@dataclass
class GPU:
    index: int
    name: str
    vendor: str              # nvidia | amd | apple | intel
    total_mb: int
    free_mb: int
    bandwidth_gbs: float
    display: bool = False    # drives a monitor, so keep extra headroom
    pcie_gen: int | None = None
    pcie_width: int | None = None

    @property
    def backend_name(self) -> str:
        """Device name llama.cpp uses in --override-tensor / -dev."""
        if self.vendor == "nvidia":
            return f"CUDA{self.index}"
        if self.vendor == "amd":
            return f"ROCm{self.index}"
        if self.vendor == "apple":
            return "Metal"
        return f"Vulkan{self.index}"


@dataclass
class CPU:
    name: str
    physical_cores: int
    logical_cores: int
    avx2: bool
    avx512: bool
    avx_vnni: bool
    amx: bool
    l3_mb: float | None
    numa_nodes: int = 1


@dataclass
class Memory:
    total_mb: int
    available_mb: int
    dimm_count: int | None
    speed_mts: int | None
    channels: int | None
    bandwidth_gbs: float      # realistic estimate, not theoretical peak
    bandwidth_source: str
    commit_free_mb: int | None = None   # Windows: memory the system can still promise (RAM + page file)


@dataclass
class Hardware:
    os: str
    gpus: list[GPU]
    cpu: CPU
    memory: Memory
    unified_memory: bool = False   # Apple Silicon: GPU and CPU share RAM
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _run(cmd: list[str], timeout: int = 15) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout if out.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_bandwidth(name: str) -> float:
    n = name.lower()
    for frag, bw in GPU_BANDWIDTH:
        if frag in n:
            return float(bw)
    return 400.0


# ---------------------------------------------------------------- GPUs
def detect_nvidia() -> list[GPU]:
    if not shutil.which("nvidia-smi"):
        return []
    q = "index,name,memory.total,memory.free,display_active,pcie.link.gen.max,pcie.link.width.max"
    out = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue

        def _int(x):
            try:
                return int(float(x))
            except (ValueError, TypeError):
                return None
        gpus.append(GPU(
            index=int(p[0]), name=p[1], vendor="nvidia",
            total_mb=_int(p[2]) or 0, free_mb=_int(p[3]) or 0,
            bandwidth_gbs=gpu_bandwidth(p[1]),
            display=(len(p) > 4 and p[4].lower() == "enabled"),
            pcie_gen=_int(p[5]) if len(p) > 5 else None,
            pcie_width=_int(p[6]) if len(p) > 6 else None,
        ))
    return _simulate(gpus)


def _simulate(gpus: list[GPU]) -> list[GPU]:
    """Testing aid, to see what an owner of a smaller PC gets without owning one:
    SPILLWAY_SIM_GPUS="1" keeps only the listed card indices ("" or "none" = a PC without a GPU),
    SPILLWAY_SIM_VRAM_MB=8192 plans as if every card had that much memory. The placement is then
    exactly what the small card would be given; the audit checks the memory really used against it."""
    keep = os.environ.get("SPILLWAY_SIM_GPUS")
    if keep is not None:
        want = {int(x) for x in keep.replace("none", "").split(",") if x.strip().isdigit()}
        gpus = [g for g in gpus if g.index in want]
        if not gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # the servers we start must not see a card either
            # ("-1", not "": Windows treats an empty value as "delete the variable")
    cap = os.environ.get("SPILLWAY_SIM_VRAM_MB")
    if cap and cap.isdigit():
        for g in gpus:
            if int(cap) < g.total_mb:
                g.free_mb = max(0, min(g.free_mb, int(cap) - 400))     # a few hundred MB for the desktop
                g.total_mb = int(cap)
    return gpus


def detect_amd() -> list[GPU]:
    if not shutil.which("rocm-smi"):
        return []
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"])
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    gpus = []
    for i, (key, v) in enumerate(sorted(data.items())):
        if not key.startswith("card"):
            continue
        total = int(v.get("VRAM Total Memory (B)", 0)) // MB
        used = int(v.get("VRAM Total Used Memory (B)", 0)) // MB
        name = v.get("Card Series") or v.get("Card series") or "AMD GPU"
        gpus.append(GPU(i, name, "amd", total, total - used, gpu_bandwidth(name)))
    return gpus


def detect_apple(mem_total_mb: int) -> list[GPU]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return []
    chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or "Apple Silicon"
    # macOS lets the GPU wire roughly 66-75% of RAM by default.
    budget = int(mem_total_mb * (0.75 if mem_total_mb > 36 * 1024 else 0.66))
    bw = 120.0
    for frag, b in (("ultra", 800), ("max", 400), ("pro", 200)):
        if frag in chip.lower():
            bw = b
            break
    return [GPU(0, chip, "apple", budget, budget, bw)]


# ---------------------------------------------------------------- CPU
def physical_core_cpus(n: int, logical: int, physical: int) -> list[int]:
    """Logical CPU ids of the first n physical cores (one per core, no SMT siblings).

    Windows numbers SMT siblings as adjacent pairs (0,1), (2,3) ...; Linux usually lists all first
    threads then all siblings, so read the real topology there."""
    n = max(1, min(n, physical))
    if logical <= physical:
        return list(range(n))
    if os.path.isdir("/sys/devices/system/cpu"):
        firsts, seen = [], set()
        for cpu in range(logical):
            path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            try:
                sib = open(path).read().strip()
            except OSError:
                continue
            if sib not in seen:
                seen.add(sib)
                firsts.append(cpu)
        if len(firsts) >= n:
            return firsts[:n]
    step = logical // physical
    return [i * step for i in range(n)]


def cpu_mask(cpus: list[int]) -> str:
    return hex(sum(1 << c for c in cpus))


def detect_cpu() -> CPU:
    name = platform.processor() or "unknown"
    flags: set[str] = set()
    l3 = None
    try:
        import cpuinfo  # py-cpuinfo
        info = cpuinfo.get_cpu_info()
        name = info.get("brand_raw", name)
        flags = set(info.get("flags", []))
        l3b = info.get("l3_cache_size")
        if isinstance(l3b, int) and l3b > 0:
            l3 = l3b / MB
    except Exception:
        if os.path.exists("/proc/cpuinfo"):
            txt = open("/proc/cpuinfo").read()
            m = re.search(r"model name\s*:\s*(.+)", txt)
            if m:
                name = m.group(1).strip()
            m = re.search(r"flags\s*:\s*(.+)", txt)
            if m:
                flags = set(m.group(1).split())
    logical = os.cpu_count() or 1
    physical = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        pass
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,L3CacheSize | ConvertTo-Json"])
        try:
            d = json.loads(out)
            d = d if isinstance(d, list) else [d]
            physical = physical or sum(int(x["NumberOfCores"]) for x in d)
            name = d[0]["Name"].strip() or name
            l3 = l3 or (sum(int(x["L3CacheSize"] or 0) for x in d) / 1024)
        except Exception:
            pass
    physical = physical or max(1, logical // 2)
    numa = 1
    if os.path.isdir("/sys/devices/system/node"):
        numa = max(1, len([d for d in os.listdir("/sys/devices/system/node") if re.match(r"node\d+$", d)]))
    return CPU(
        name=name, physical_cores=physical, logical_cores=logical,
        avx2="avx2" in flags or _name_implies(name, "avx2"),
        avx512=any(f.startswith("avx512f") for f in flags) or _name_implies(name, "avx512"),
        avx_vnni="avx_vnni" in flags or "avx512_vnni" in flags or "avx512vnni" in flags,
        amx=any(f.startswith("amx") for f in flags),
        l3_mb=l3, numa_nodes=numa,
    )


def _name_implies(name: str, isa: str) -> bool:
    """Fallback when flags are unavailable: Zen4/Zen5 and modern Intel have AVX2/AVX-512."""
    n = name.lower()
    zen45 = re.search(r"(ryzen|threadripper|epyc).*\b(7\d{2,3}|8\d{3}|9\d{3})", n)
    if isa == "avx2":
        return bool(re.search(r"ryzen|threadripper|epyc|core\(tm\) i|core ultra|xeon", n))
    if isa == "avx512":
        return bool(zen45) or "xeon" in n
    return False


# ---------------------------------------------------------------- RAM
def _platform_channels(cpu_name: str, dimms: int | None) -> int:
    n = cpu_name.lower()
    if "epyc" in n:
        cap = 12 if re.search(r"9\d{3}", n) else 8
    elif "threadripper pro" in n or re.search(r"threadripper.*\b(79|99)\d5wx", n):
        cap = 8
    elif "threadripper" in n:
        cap = 4
    elif "xeon w" in n:
        cap = 8 if re.search(r"w[79]-", n) else 4
    elif "xeon" in n:
        cap = 8
    elif "apple" in n or platform.system() == "Darwin":
        cap = 8
    else:
        cap = 2
    return max(1, min(cap, dimms or cap))


def commit_free_mb() -> int | None:
    """Windows only: how much more memory the system can commit right now. GPU memory counts
    against this limit too, so a load can fail with plenty of VRAM and RAM free."""
    if platform.system() != "Windows":
        return None
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = _MS()
        s.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return int(s.ullAvailPageFile // MB)
    except Exception:
        pass
    return None


def detect_memory(cpu_name: str, known: tuple | None = None) -> Memory:
    total = avail = 0
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, avail = vm.total // MB, vm.available // MB
    except Exception:
        if hasattr(os, "sysconf"):
            try:
                total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // MB
                avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") // MB
            except (ValueError, OSError):
                pass
    dimms = speed = None
    if known is not None:
        dimms, speed = known
    elif platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_PhysicalMemory | Select-Object Speed,ConfiguredClockSpeed | ConvertTo-Json"])
        try:
            d = json.loads(out)
            d = d if isinstance(d, list) else [d]
            dimms = len(d)
            speeds = [int(x.get("ConfiguredClockSpeed") or x.get("Speed") or 0) for x in d]
            speed = max(speeds) or None
        except Exception:
            pass
    elif shutil.which("dmidecode"):
        out = _run(["dmidecode", "-t", "memory"])
        sp = [int(m) for m in re.findall(r"Configured Memory Speed:\s*(\d+)", out)]
        if sp:
            dimms, speed = len(sp), max(sp)
    if platform.system() == "Darwin":
        # Unified memory: bandwidth comes from the chip, handled with the Apple GPU entry.
        chans = 8
        bw = 100.0
        src = "Apple unified memory estimate"
    else:
        chans = _platform_channels(cpu_name, dimms)
        mts = speed or (4800 if "ddr5" in cpu_name.lower() else 3200)
        peak = chans * mts * 8 / 1000          # GB/s, 64-bit per channel
        bw = peak * 0.70                        # realistic sustained for llama.cpp
        src = f"{chans}ch x {mts} MT/s{'' if speed else ' (speed guessed)'}, 70% of {peak:.0f} GB/s peak"
    commit = commit_free_mb()
    sim = os.environ.get("SPILLWAY_SIM_RAM_MB")          # testing aid, see _simulate
    if sim and sim.isdigit() and int(sim) < total:
        used = total - avail
        total = int(sim)
        avail = max(1024, total - min(used, total // 4))
        commit = min(commit, avail + 4096) if commit is not None else None
    return Memory(total, avail, dimms, speed, chans, round(bw, 1), src, commit)


# ---------------------------------------------------------------- main entry
def _ram_total_mb() -> int:
    try:
        import psutil
        return psutil.virtual_memory().total // MB
    except Exception:
        return 0


def _cpu_and_memory(refresh: bool = False) -> tuple[CPU, Memory]:
    """CPU model, instruction sets and DIMM layout cost seconds to query and never change on a machine,
    so they are remembered for 30 days (per machine, core count and RAM size). Free RAM is always live."""
    key = f"{platform.node()}|{os.cpu_count()}|{_ram_total_mb()}|{platform.system()}"
    if not refresh and not os.environ.get("SPILLWAY_HW_REFRESH"):
        try:
            d = json.loads(HW_CACHE.read_text())
            if d.get("key") == key and time.time() - d.get("at", 0) < 30 * 86400:
                cpu = CPU(**d["cpu"])
                return cpu, detect_memory(cpu.name, (d["dimms"], d["speed"]))
        except (OSError, ValueError, TypeError, KeyError):
            pass
    cpu = detect_cpu()
    mem = detect_memory(cpu.name)
    try:
        HW_CACHE.parent.mkdir(parents=True, exist_ok=True)
        HW_CACHE.write_text(json.dumps({"key": key, "at": time.time(), "cpu": asdict(cpu),
                                        "dimms": mem.dimm_count, "speed": mem.speed_mts}))
    except OSError:
        pass
    return cpu, mem


def detect(gpu_filter: list[int] | None = None, refresh: bool = False) -> Hardware:
    cpu, mem = _cpu_and_memory(refresh)
    gpus = detect_nvidia() or detect_amd()
    unified = False
    if not gpus:
        gpus = detect_apple(mem.total_mb)
        unified = bool(gpus)
        if unified:
            mem.bandwidth_gbs = gpus[0].bandwidth_gbs
    if gpu_filter is not None:
        gpus = [g for g in gpus if g.index in gpu_filter]
    hw = Hardware(os=platform.system(), gpus=gpus, cpu=cpu, memory=mem, unified_memory=unified)
    if not cpu.avx2:
        hw.notes.append("CPU has no AVX2: CPU-side layers will be very slow. Keep as much as possible on GPU.")
    for g in gpus:
        used = g.total_mb - g.free_mb
        if used > 2048:
            hw.notes.append(f"GPU {g.index} ({g.name}) already has {used/1024:.1f} GB in use by other programs. "
                            f"Close them or pass --assume-empty to plan with the full card.")
    return hw


def format_report(hw: Hardware) -> str:
    L = [f"OS: {hw.os}"]
    c = hw.cpu
    isa = [x for x, ok in (("AVX2", c.avx2), ("AVX-512", c.avx512), ("VNNI", c.avx_vnni), ("AMX", c.amx)) if ok]
    L.append(f"CPU: {c.name}")
    L.append(f"     {c.physical_cores} cores / {c.logical_cores} threads, ISA: {', '.join(isa) or 'basic'}"
             + (f", L3 {c.l3_mb:.0f} MB" if c.l3_mb else "") + (f", NUMA nodes {c.numa_nodes}" if c.numa_nodes > 1 else ""))
    m = hw.memory
    L.append(f"RAM: {m.total_mb/1024:.1f} GB total, {m.available_mb/1024:.1f} GB free")
    L.append(f"     est. bandwidth {m.bandwidth_gbs:.0f} GB/s ({m.bandwidth_source})")
    if not hw.gpus:
        L.append("GPU: none detected (CPU-only mode)")
    for g in hw.gpus:
        pcie = f", PCIe {g.pcie_gen}.0 x{g.pcie_width}" if g.pcie_gen else ""
        L.append(f"GPU {g.index}: {g.name}  {g.total_mb/1024:.1f} GB ({g.free_mb/1024:.1f} GB free), "
                 f"~{g.bandwidth_gbs:.0f} GB/s{pcie}{'  [display]' if g.display else ''}")
    if hw.unified_memory:
        L.append("     (unified memory: GPU budget is a share of system RAM)")
    for n in hw.notes:
        L.append(f"note: {n}")
    return "\n".join(L)
