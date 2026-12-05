"""Auto-tuner: staged search over real llama-server runs, keeps the fastest configuration.

Stage 0  make sure the planner's choice loads at full context (backs off on out-of-memory)
Stage 1  placement   : expert cache vs static vs mixed (MoE), FFN split vs layer split (dense),
                       one GPU vs several, tensor/row split, and llama.cpp's own --fit as a baseline
Stage 2  CPU         : thread count, expert-cache CPU share (only when the CPU does real work)
Stage 3  speculative : MTP heads, a draft model, n-gram drafting, and combinations
Stage 4  batching    : ubatch size (prompt processing vs VRAM)

Each stage starts from the best result so far; the winner is saved as a profile that `run` uses.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

from . import bench
from .hardware import Hardware
from .llama import ROOT
from .model import ModelInfo
from .planner import PlanOptions, plan as make_plan
from . import spec as specmod

PROFILES = ROOT / "profiles"


def profile_key(m: ModelInfo, hw: Hardware, opts: PlanOptions, caps: dict) -> str:
    st = os.stat(m.files[0])
    gpus = ";".join(f"{g.name}:{g.total_mb}" for g in sorted(hw.gpus, key=lambda g: g.index))
    raw = (f"{os.path.abspath(m.path)}|{st.st_size}|{gpus}|{hw.cpu.name}|{hw.memory.total_mb}|{opts.ctx}|"
           f"{opts.kv_type}|{opts.ctx_priority}|{caps.get('binary')}")
    if opts.mmproj:            # measured with the image projector in VRAM: a different budget, a different profile
        raw += f"|mmproj:{os.path.basename(opts.mmproj)}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def load_profile(key: str) -> dict | None:
    p = PROFILES / f"{key}.json"
    return json.loads(p.read_text()) if p.exists() else None


def save_profile(key: str, data: dict) -> Path:
    PROFILES.mkdir(exist_ok=True)
    p = PROFILES / f"{key}.json"
    p.write_text(json.dumps(data, indent=2))
    return p


def _score(r: dict, objective: str, ref: dict | None) -> float:
    tg, pp = r.get("tg", 0.0), r.get("pp", 0.0)
    if objective == "prefill":
        return pp + tg / 1000
    if objective == "balanced" and ref and ref.get("tg") and ref.get("pp"):
        return 0.75 * tg / ref["tg"] + 0.25 * pp / ref["pp"]
    return tg + pp / 100000


def _better(new: dict, cur: dict) -> bool:
    """Should `new` replace `cur` when decode speed is the goal? Single runs differ by a few percent, so a decode
    gain under 3% is a tie; ties stay with the earlier, simpler candidate unless prompt processing gets clearly
    faster, and a modest decode gain is refused when it costs prompt processing."""
    tg = new.get("tg", 0.0) / cur["tg"] - 1 if cur.get("tg") else 1.0
    pp = new.get("pp", 0.0) / cur["pp"] - 1 if cur.get("pp") and new.get("pp") else 0.0
    if tg > 0.03:
        return not (tg < 0.10 and pp < -0.07)
    if tg > -0.03:
        return pp > 0.10
    return False


def _opts_dict(o: PlanOptions, **changes) -> dict:
    d = {k: copy.deepcopy(v) for k, v in vars(o).items()}
    d.update(changes)
    return d


def _same(a: dict, b: dict) -> bool:
    keys = ("ctx", "ctk", "ngl", "ts", "ot", "threads", "ubatch", "moe_cache_mib", "moe_cache_cpu_share",
            "devices", "split_mode", "spec", "native_fit", "load_mode", "prio", "parallel", "cpu_mask")
    return all(a.get(k) == b.get(k) for k in keys)


class NoFit(RuntimeError):
    """No placement of this model loads on this machine right now."""


class Tuner:
    def __init__(self, m: ModelInfo, hw: Hardware, opts: PlanOptions, caps: dict, server: str,
                 quick: bool, objective: str, verbose: bool, extra_dirs: list[str] | None = None,
                 greedy: bool = False, budget_s: float | None = None):
        self.m, self.hw, self.caps, self.server = m, hw, caps, server
        # time box (first run of a model): stop starting new candidates once the next one would overrun
        self.budget_s, self.t_start, self.longest, self.cut_short = budget_s, time.time(), 0.0, False
        self.quick, self.objective, self.verbose = quick, objective, verbose
        self.base_opts = copy.deepcopy(opts)
        self.base_opts.objective = objective
        self.results: list[dict] = []
        self.ref: dict | None = None
        self.extra_dirs = extra_dirs
        self.last_error = ""
        self.greedy = greedy

    # ------------------------------------------------------------ helpers
    def _plan(self, **changes):
        o = copy.deepcopy(self.base_opts)
        for k, v in changes.items():
            setattr(o, k, v)
        return make_plan(self.m, copy.deepcopy(self.hw), o, self.caps), o

    def _measure(self, label: str, opts: PlanOptions, settings: dict) -> dict | None:
        print(f"[{label}] ...", end=" ", flush=True)
        t = time.time()
        limit = {g.index: g.total_mb for g in self.hw.gpus if getattr(g, "vendor", "") == "nvidia"}
        r = bench.run(self.server, settings, self.m.path, self.caps, label=label, quick=self.quick,
                      verbose=self.verbose, greedy=self.greedy, vram_limit=limit,
                      time_cap_ms=20000 if self.budget_s is not None else 0)
        self.longest = max(self.longest, time.time() - t)
        if "error" in r:
            self.last_error = r["error"]
            self.last_detail = r.get("detail")
            self.last_over_mb = r.get("over_mb", 0)
            print(f"failed ({r.get('detail') or r['error']})  log: {r.get('log')}")
            return None
        extra = f"  draft accept {r['draft_accept']*100:.0f}%" if "draft_accept" in r else ""
        print(f"decode {r['tg']:.1f} tok/s   prefill {r['pp']:.0f} tok/s{extra}   ({time.time()-t:.0f}s)")
        entry = {"label": label, "opts": opts, "settings": settings, "result": r}
        self.results.append(entry)
        if self.ref is None:
            self.ref = r
        return entry

    def _best(self) -> dict:
        if self.objective != "decode":
            return max(self.results, key=lambda e: _score(e["result"], self.objective, self.ref))
        cur = self.results[0]
        for e in self.results[1:]:
            if _better(e["result"], cur["result"]):
                cur = e
        return cur

    def _climb_draft_length(self) -> None:
        """When the longest draft tested is also the fastest, keep lengthening while it still pays."""
        for _ in range(4):
            runs = [e for e in self.results if (e["opts"].spec or {}).get("n_max")
                    and "ngram-mod" not in e["opts"].spec["types"]]
            if not runs:
                return
            top = max(runs, key=lambda e: e["result"]["tg"])
            sp = top["opts"].spec
            same = [e for e in runs if e["opts"].spec.get("draft") == sp.get("draft")
                    and e["opts"].spec["types"] == sp["types"]]
            n = sp["n_max"]
            if n < max(e["opts"].spec["n_max"] for e in same) or n >= 8:
                return                                  # 8 is also the DFlash block size
            others = [e["result"]["tg"] for e in same if e is not top]
            if others and top["result"]["tg"] < max(others) * 1.02:
                return
            label = re.sub(r"n=\d+", f"n={n + 1}", top["label"])
            if self._try(label, **_opts_dict(top["opts"], spec=dict(sp, n_max=n + 1))) is None:
                return

    def _out_of_time(self) -> bool:
        if self.budget_s is None or time.time() - self.t_start + self.longest <= self.budget_s:
            return False
        self.cut_short = True
        return True

    def _try(self, label: str, **changes) -> dict | None:
        if self._out_of_time():
            return None
        p, o = self._plan(**changes)
        if any(_same(p.settings, e["settings"]) for e in self.results):
            return None
        return self._measure(label, o, p.settings)

    # ------------------------------------------------------------ stages
    def stage0(self) -> None:
        scale = self.base_opts.vram_scale
        lm = self.base_opts.load_mode
        tries = 0
        for _ in range(6):
            p, o = self._plan(vram_scale=scale, load_mode=lm)
            print(f"Planner: {p.strategy}, ctx {p.settings['ctx']}, KV {p.settings['ctk']}, "
                  f"est ~{p.est_tps:.0f} tok/s")
            if self._measure("planner", o, p.settings):
                self.base_opts.vram_scale = scale
                self.base_opts.load_mode = lm
                if tries:                       # retries are not the user's measuring time: restart the time box
                    self.t_start = time.time()
                return
            tries += 1
            if not self.base_opts.ctx:          # a looser retry must not come back with a longer context
                self.base_opts.ctx = p.settings["ctx"]
            if self.last_error != "out of memory" and p.settings.get("moe_cache_mib") \
                    and self.base_opts.expert_mode != "static":
                self.base_opts.expert_mode = "static"      # the expert cache was refused: place experts fixed instead
                print("   expert cache not accepted: placing experts without a cache")
                continue
            if self.last_error != "out of memory":
                raise RuntimeError(f"llama-server failed to start: {self.last_error} "
                                   f"(log: {bench.LOGS / 'planner.log'})")
            if lm is None and p.settings.get("load_mode") == "none" and self.caps.get("load_mode") \
                    and not getattr(self, "last_detail", None):     # a card over its size is not a RAM problem
                lm = "mmap"         # copying the weights into RAM is the usual reason; read them from disk instead
                print("   out of memory: reading weights from disk on demand instead of copying them into RAM")
                continue
            over = getattr(self, "last_over_mb", 0)
            if over and self.hw.gpus:            # measured overshoot: give back exactly that much, in one step
                scale = max(0.3, min(scale * 0.93, scale - over / max(1, max(g.free_mb for g in self.hw.gpus))))
            else:
                scale *= 0.93
            print(f"   out of memory: packing GPUs {100*(1-scale):.0f}% looser")
        free = self.hw.memory.available_mb / 1024
        raise NoFit(f"This model does not fit in the memory that is free right now ({free:.0f} GB of RAM "
                           f"free). Close other programs and try again, or use a smaller version of the model.")

    def stage1(self) -> None:
        m, caps = self.m, self.caps
        if m.is_moe and caps.get("moe_cache"):
            for mode in ("mixed", "cache", "static"):
                self._try(f"experts {mode}", expert_mode=mode)
            if self._best()["opts"].expert_mode == "mixed" and self._best()["settings"].get("moe_cache_mib"):
                for frac in ((0.6,) if self.quick else (0.2, 0.6)):
                    self._try(f"cache share {int(frac*100)}%", **_opts_dict(self._best()["opts"], cache_frac=frac))
        if not m.is_moe:
            for mode in ("ffn", "layers"):
                self._try(f"dense {mode}", dense_mode=mode)
        if len(self.hw.gpus) > 1 and self.base_opts.gpu_set is None:
            best = self._best()
            p = make_plan(m, copy.deepcopy(self.hw), best["opts"], caps)
            if len(p.devices) > 1 and p.strategy == "full-gpu" and not self.quick:
                for sm in ("tensor", "row"):
                    if sm in caps.get("split_modes", []):
                        self._try(f"split {sm}", **_opts_dict(best["opts"], split_mode=sm))
            elif len(p.devices) == 1:
                self._try("all GPUs", **_opts_dict(best["opts"], gpu_set=[g.index for g in self.hw.gpus]))
        if caps.get("fit") and not self.quick:
            self._try("llama.cpp --fit", native_fit=True)

    def stage2(self) -> None:
        best = self._best()
        p = make_plan(self.m, copy.deepcopy(self.hw), best["opts"], self.caps)
        if (p.cpu_spill_mb + p.cpu_weights_mb) <= 2048:
            return
        phys = self.hw.cpu.physical_cores
        for t in sorted({max(1, phys // 2), min(phys, 24), phys} - {p.settings["threads"]}):
            self._try(f"threads {t}", **_opts_dict(best["opts"], threads=t))
        best = self._best()
        if best["settings"].get("cpu_mask"):
            self._try("unpinned threads", **_opts_dict(best["opts"], pin=False, prio=0))
        best = self._best()
        cur_lm = best["settings"].get("load_mode", "auto")
        if self.caps.get("load_mode"):
            other = "mmap" if cur_lm == "none" else "none"
            self._try(f"load {other}", **_opts_dict(best["opts"], load_mode=other))
        best = self._best()
        if best["settings"].get("moe_cache_mib") and self.caps.get("moe_cache_cpu_share"):
            for share in ((0.25,) if self.quick else (0.15, 0.35)):
                self._try(f"cache cpu-share {share}", **_opts_dict(best["opts"], cpu_share=share))

    def stage3(self) -> None:
        best = self._best()
        p = make_plan(self.m, copy.deepcopy(self.hw), best["opts"], self.caps)
        cpu_heavy = (p.cpu_spill_mb + p.cpu_weights_mb) > 2048
        found = {"drafts": [], "mtp_variant": None}
        if "draft-simple" in self.caps.get("spec_types", []) or "draft-mtp" in self.caps.get("spec_types", []):
            print("Looking for MTP variants and draft models ...", flush=True)
            found = specmod.find_candidates(self.m, self.extra_dirs)
        if found.get("mtp_variant"):
            print(f"tip: an MTP-enabled copy of this model exists: {found['mtp_variant']}\n"
                  f"     tune that file instead for built-in speculative decoding.")
        options = specmod.spec_options(self.m, self.caps, found, cpu_heavy)
        if not options:
            return
        model_opts = [(lb, s) for lb, s in options if "ngram-mod" not in s["types"]]
        ngram = next((s for lb, s in options if s["types"] == ["ngram-mod"]), None)
        for label, sp in (model_opts[:4] if self.quick else model_opts):
            self._try(f"spec {label}", **_opts_dict(best["opts"], spec=sp))
        self._climb_draft_length()
        if ngram:
            self._try("spec ngram-mod", **_opts_dict(best["opts"], spec=ngram))
            top = self._best()
            if top["opts"].spec and "ngram-mod" not in top["opts"].spec["types"]:
                self._try(f"{top['label']} + ngram",
                          **_opts_dict(top["opts"], spec=specmod.combine(top["opts"].spec, ngram)))

    def stage4(self) -> None:
        best = self._best()
        cur = best["settings"]["ubatch"]
        for ub in (512, 2048):
            if ub != cur:
                self._try(f"ubatch {ub}", **_opts_dict(best["opts"], ubatch=ub, batch=max(2048, ub * 2)))

    def run(self) -> dict:
        t0 = time.time()
        self.stage0()
        # with a time box, test drafting first: it is the largest single gain when a drafter exists
        order = ((self.stage3, self.stage1, self.stage2, self.stage4) if self.budget_s is not None
                 else (self.stage1, self.stage2, self.stage3, self.stage4))
        for st in order:
            st()
        best = self._best()
        r = best["result"]
        base = self.results[0]["result"]
        print(f"\nBest: {best['label']}  ->  decode {r['tg']:.1f} tok/s, prefill {r['pp']:.0f} tok/s  "
              f"({r['tg']/base['tg']:.2f}x the planner's first guess, {len(self.results)} runs, "
              f"{(time.time()-t0)/60:.1f} min)")
        if self.cut_short:
            print("Stopped at the time limit with the best found so far. `spillway tune` runs the full search.")
        return {"label": best["label"], "settings": best["settings"], "result": r, "partial": self.cut_short,
                "all": [{"label": e["label"], "result": {k: v for k, v in e["result"].items() if k != "log"}}
                        for e in self.results],
                "tuned_at": time.strftime("%Y-%m-%d %H:%M"), "model": self.m.path,
                "objective": self.objective}


def tune(m: ModelInfo, hw: Hardware, opts: PlanOptions, caps: dict, server: str, quick: bool = False,
         objective: str = "decode", verbose: bool = False, extra_dirs: list[str] | None = None,
         greedy: bool = False, budget_s: float | None = None) -> dict:
    return Tuner(m, hw, opts, caps, server, quick, objective, verbose, extra_dirs, greedy, budget_s).run()
