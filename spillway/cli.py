"""Command line interface: hw | doctor | inspect | plan | bench | tune | run | chat | generate | fetch-llama | config.

plan, run (alias serve), bench, chat and generate go to the native engine first (spillway.native.cli.dispatch);
whatever it does not take over is handled here on the llama.cpp backend."""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from . import __version__
from .hardware import detect, format_report
from .llama import (find_binary, capabilities, default_caps, render_args, quote_cmd, fetch, load_config,
                    save_config)
from .model import inspect
from .planner import PlanOptions, plan


# ------------------------------------------------------------------ shared helpers
def _hw(a):
    gpus = [int(x) for x in a.gpus.split(",")] if getattr(a, "gpus", None) else None
    hw = detect(gpus)
    if getattr(a, "cpu_only", False):
        hw.gpus = []
    if getattr(a, "ram_bw", None):
        hw.memory.bandwidth_gbs = a.ram_bw
        hw.memory.bandwidth_source = "user override"
    return hw


def _caps(required: bool = False):
    server = find_binary("llama-server")
    if not server:
        if required and sys.stdin and sys.stdin.isatty():
            try:
                ans = input("llama.cpp is not installed yet. Download the latest build for this machine now? [Y/n] ")
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans.strip().lower() not in ("n", "no"):
                fetch()
                server = find_binary("llama-server")
                if server:
                    return server, capabilities(server, refresh=True)
        if required:
            sys.exit("llama-server not found. Run:  spillway fetch-llama   (or spillway config --llama-dir <folder>)")
        return None, default_caps()
    return server, capabilities(server)


def _opts(a, m=None) -> PlanOptions:
    o = _base_opts(a)
    if m is not None and not getattr(a, "no_mmproj", False):
        from .spec import find_mmproj
        mm = find_mmproj(m)
        if mm:
            o.mmproj = mm
            o.mmproj_mb = os.path.getsize(mm) / 2 ** 20 * 1.1 + 256
    return o


def _base_opts(a) -> PlanOptions:
    return PlanOptions(ctx=a.ctx, kv_type=a.kv, ctx_priority=a.ctx_priority, max_auto_ctx=a.max_ctx,
                       assume_empty=a.assume_empty, reserve_mb=a.reserve_mb, ubatch=a.ubatch, threads=a.threads,
                       expert_mode=a.experts, dense_mode=a.dense, parallel=a.parallel,
                       objective=getattr(a, "objective", "decode"), pin=not getattr(a, "no_pin", False))


def _model_dirs(a) -> list[str]:
    dirs = list(load_config().get("model_dirs", []))
    if getattr(a, "model_dirs", None):
        dirs += a.model_dirs.split(";")
    return dirs


def _default_spec(m, p, caps: dict, a) -> dict | None:
    """Speculative decoding to use without tuning: only the safe, well-proven cases."""
    choice = getattr(a, "spec", "auto")
    types = set(caps.get("spec_types") or [])
    if choice == "off":
        return None
    if a.draft:
        return {"types": ["draft-simple"], "draft": a.draft, "draft_size": os.path.getsize(a.draft), "n_max": 6}
    cpu_heavy = (p.cpu_spill_mb + p.cpu_weights_mb) > 2048
    if choice in ("auto", "mtp") and m.has_mtp and "draft-mtp" in types and (choice == "mtp" or not cpu_heavy):
        # MTP on a model that runs from VRAM is a reliable win; with experts in RAM, let `tune` decide
        return {"types": ["draft-mtp"], "n_max": 2}           # measured best on Qwen3.6 MTP (81% accepted)
    if choice == "auto" and not m.has_mtp:
        # cheap: the GGUF index is cached after the first scan
        from . import spec as specmod
        found = specmod.find_candidates(m, _model_dirs(a))
        dt = "draft-dflash2" if "draft-dflash2" in types else ("draft-dflash" if "draft-dflash" in types else None)
        if found.get("dflash") and found["dflash"][0].get("lilicorr") and "draft-dflash" in types:
            d = found["dflash"][0]
            return {"types": ["draft-dflash"], "draft": d["path"], "draft_size": d["size"], "n_max": 6}
        if found.get("dflash") and dt:
            d = found["dflash"][0]
            if not d.get("v2") and "draft-dflash" in types:
                dt = "draft-dflash"
            # measured on Qwen3.8: half the block size drafts accept more often and ran fastest
            return {"types": [dt], "draft": d["path"], "draft_size": d["size"], "n_max": max(2, d["block"] // 2)}
    if choice == "ngram" and "ngram-mod" in types:
        return {"types": ["ngram-mod"], "ngram_match": 24, "ngram_min": 48 if m.is_moe else 16,
                "ngram_max": 64 if m.is_moe else 32}
    return None


def _maybe_fetch_draft(m, a) -> None:
    """Before measuring: if this model has no drafter on disk, see whether one is published and offer it."""
    if m.has_mtp or getattr(a, "offline", False):
        return
    try:
        from . import spec as specmod, fetch_draft
        found = specmod.find_candidates(m, _model_dirs(a))
        if not (found.get("mtp_heads") or found.get("dflash")):
            fetch_draft.offer(m)
    except Exception as e:                       # a lookup problem must never stop the model from starting
        if os.environ.get("SPILLWAY_DEBUG"):
            raise
        print(f"(draft model lookup skipped: {e})")


def cmd_fetch_draft(a):
    from . import fetch_draft
    m = inspect(a.model)
    if m.has_mtp:
        print("This model has draft heads built in. Nothing to download.")
        return
    got = fetch_draft.offer(m, yes=a.yes, force=True)
    for g in got:
        print(f"Saved: {g}")
    if got:
        print(f"Run `spillway tune \"{m.path}\"` (or `spillway run --replan`) to measure with it.")


def _plan_with_spec(m, hw, opts, caps, a):
    p = plan(m, copy.deepcopy(hw), opts, caps)
    sp = _default_spec(m, p, caps, a)
    if sp:
        opts.spec = sp
        p = plan(m, copy.deepcopy(hw), opts, caps)
    return p


def _env_lines(env: dict) -> list[str]:
    if not env:
        return []
    if os.name == "nt":
        return [f"set {k}={v}       (PowerShell: $env:{k}=\"{v}\")" for k, v in env.items()]
    return [f"export {k}={v}" for k, v in env.items()]


def _write_script(path: Path, env: dict, cmd: str) -> None:
    if path.suffix.lower() in (".bat", ".cmd"):
        body = "@echo off\r\n" + "".join(f"set {k}={v}\r\n" for k, v in env.items()) + cmd + "\r\n"
    else:
        body = "#!/bin/sh\n" + "".join(f"export {k}={v}\n" for k, v in env.items()) + "exec " + cmd + "\n"
    path.write_text(body)
    if os.name != "nt":
        path.chmod(0o755)
    print(f"Saved launcher: {path}")


# ------------------------------------------------------------------ commands
def cmd_hw(a):
    hw = _hw(a)
    print(json.dumps(hw.to_dict(), indent=2) if a.json else format_report(hw))


def cmd_doctor(a):
    from .doctor import report
    hw = _hw(a)
    print(format_report(hw), "\n")
    m = inspect(a.model) if a.model else None
    print(report(hw, m, _model_dirs(a)))


def cmd_inspect(a):
    print(inspect(a.model).summary())


def cmd_plan(a):
    hw, m = _hw(a), inspect(a.model)
    server, caps = _caps()
    p = _plan_with_spec(m, hw, _opts(a, m), caps, a)
    if a.json:
        print(json.dumps({"strategy": p.strategy, "settings": p.settings, "est_tps": p.est_tps,
                          "warnings": p.warnings, "notes": p.notes}, indent=2, default=str))
        return
    print(m.summary(), "\n")
    print(p.describe(), "\n")
    if not server:
        print("(llama.cpp not found: assuming a current build. Run `spillway fetch-llama`.)")
    if m.has_mtp and not (p.settings.get("spec") or {}).get("types"):
        print("tip: this model has MTP heads; `spillway tune` will test speculative decoding with them.")
    cmd = quote_cmd([server or "llama-server"] + render_args(p.settings, m.path, caps))
    print("Command:")
    for line in _env_lines(p.settings["env"]):
        print("  " + line)
    print("  " + cmd)
    if a.save_script:
        _write_script(Path(a.save_script), p.settings["env"], cmd)


def cmd_bench(a):
    from . import bench
    from .tuner import profile_key, load_profile
    hw, m = _hw(a), inspect(a.model)
    server, caps = _caps(required=True)
    opts = _opts(a, m)
    prof = None if a.replan else load_profile(profile_key(m, hw, opts, caps))
    if prof:
        settings, label = prof["settings"], "profile"
        print(f"Benchmarking saved profile ({prof['label']})")
    else:
        p = _plan_with_spec(m, hw, opts, caps, a)
        print(p.describe())
        settings, label = p.settings, "plan"
    r = bench.run(server, settings, m.path, caps, label=label, verbose=a.verbose, greedy=a.greedy)
    print(json.dumps(r, indent=2))


def cmd_check(a):
    from . import check
    from .tuner import profile_key, load_profile
    from .paths import ROOT
    hw, m = _hw(a), inspect(a.model)
    server, caps = _caps(required=True)
    opts = _opts(a, m)
    prof = None if a.replan else load_profile(profile_key(m, hw, opts, caps))
    if prof:
        settings = prof["settings"]
        print(f"Checking the saved settings ({prof['label']})")
    else:
        settings = _plan_with_spec(m, hw, opts, caps, a).settings
        print("No saved settings for this model yet: checking the planned ones.")
    res = check.run(server, settings, m.path, caps)
    if res:
        out = ROOT / "profiles" / "logs" / f"check_{os.path.basename(m.path)}.json"
        check.save(res, out)
        print(f"Both sets of answers: {out}")


def cmd_tune(a):
    from .tuner import tune, profile_key, save_profile
    hw, m = _hw(a), inspect(a.model)
    server, caps = _caps(required=True)
    opts = _opts(a, m)
    if a.draft:
        opts.spec = {"types": ["draft-simple"], "draft": a.draft, "draft_size": os.path.getsize(a.draft), "n_max": 6}
    print(m.summary(), "\n")
    _maybe_fetch_draft(m, a)
    best = tune(m, hw, opts, caps, server, quick=a.quick, objective=a.objective, verbose=a.verbose,
                extra_dirs=_model_dirs(a), greedy=a.greedy)
    path = save_profile(profile_key(m, hw, _opts(a, m), caps), best)
    print(f"Saved profile: {path}\nStart it with:  spillway run \"{m.path}\"")


def _slow_drive_note(m) -> str | None:
    """Sample the drive the model is on. A slow (USB or network) drive is the usual reason a model
    takes minutes to start, and the user should hear that from us rather than wonder."""
    import random
    import time
    try:
        files = list(getattr(m, "files", None) or [m.path])
        total = sum(os.path.getsize(f) for f in files)
        f = max(files, key=os.path.getsize)
        size, chunk = os.path.getsize(f), 32 * 2 ** 20
        if size < 4 * chunk:
            return None
        with open(f, "rb", buffering=0) as fh:
            fh.seek(random.randrange(chunk, size - 2 * chunk) // 4096 * 4096)
            t = time.perf_counter()
            n = len(fh.read(chunk))
            dt = max(time.perf_counter() - t, 1e-6)
        mbs = n / 2 ** 20 / dt
        secs = total / 2 ** 20 / mbs
        if mbs < 200 and secs > 60:
            return (f"This model is on a slow drive (about {mbs:.0f} MB/s), so loading it takes about "
                    f"{max(1, round(secs / 60))} min. On an internal SSD it loads in seconds.")
    except (OSError, ValueError):
        pass
    return None


def cmd_run(a):
    from .tuner import tune, profile_key, load_profile, save_profile, NoFit
    from .template import note as _template_note
    hw, m = _hw(a), inspect(a.model)
    server, caps = _caps(required=True)
    opts = _opts(a, m)
    if _template_note(m.path):
        print(_template_note(m.path))
    slow = None if a.dry_run else _slow_drive_note(m)
    if slow:
        print(slow, flush=True)
    if opts.mmproj:
        print(f"Image input: on ({os.path.basename(opts.mmproj)}, "
              f"{os.path.getsize(opts.mmproj) / 2 ** 30:.1f} GB). --no-mmproj turns it off.")
    key = profile_key(m, hw, opts, caps)
    prof = None if a.replan else load_profile(key)
    if prof:
        settings = prof["settings"]
        print(f"Using tuned profile: {prof['label']}, {prof['result'].get('tg', 0):.1f} tok/s decode "
              f"(measured {prof['tuned_at']})")
    else:
        settings = None
        if not a.no_tune and not a.dry_run:
            print(f"First run of this model on this machine: measuring the fastest settings, about "
                  f"{max(1, round(a.tune_budget / 60))} min, one time only. (Skip with --no-tune or Ctrl+C.)\n",
                  flush=True)
            _maybe_fetch_draft(m, a)
            try:
                best = tune(m, hw, opts, caps, server, quick=True, objective=a.objective,
                            extra_dirs=_model_dirs(a), budget_s=a.tune_budget)
                save_profile(key, best)
                settings = best["settings"]
            except KeyboardInterrupt:
                print("\nMeasuring skipped. Starting with the planned settings.")
            except NoFit as e:                   # nothing loads: say so plainly instead of starting a doomed server
                print(f"error: {e}")
                sys.exit(1)
            except RuntimeError as e:
                print(f"Measuring failed ({e}). Starting with the planned settings.")
        if settings is None:
            p = _plan_with_spec(m, hw, opts, caps, a)
            print(p.describe())
            settings = p.settings
    if not a.dry_run and not a.extra:
        from .template import choose as _template_choose
        _template_choose(server, settings, m.path, caps)        # no-op unless the file lacks a chat template
    argv = [server] + render_args(settings, m.path, caps) + ["--host", a.host, "--port", str(a.port)]
    if a.extra:
        argv += a.extra
    env = dict(os.environ, **settings.get("env", {}))
    print("\n$ " + quote_cmd(argv))
    print(f"\nOpenAI-compatible API: http://{a.host}:{a.port}/v1   (web UI: http://{a.host}:{a.port})\n", flush=True)
    if a.dry_run:
        return
    try:
        sys.exit(subprocess.call(argv, env=env))
    except KeyboardInterrupt:
        pass


def cmd_fetch(a):
    fetch(Path(a.dest).resolve() if a.dest else None)
    server = find_binary("llama-server")
    if server:
        capabilities(server, refresh=True)


def cmd_engines(a):
    from .native import libs
    if a.action == "list":
        print(libs.status())
        return
    if not a.zip:
        raise ValueError(f"spillway engines {a.action} needs a zip file name.")
    print(libs.pack(a.zip) if a.action == "pack" else libs.install(a.zip))


def cmd_config(a):
    cfg = load_config()
    if a.llama_dir:
        cfg["llama_dir"] = str(Path(a.llama_dir).resolve())
        cfg.pop("caps", None)
    if a.add_model_dir:
        cfg.setdefault("model_dirs", [])
        if a.add_model_dir not in cfg["model_dirs"]:
            cfg["model_dirs"].append(a.add_model_dir)
    save_config(cfg)
    print(json.dumps({k: v for k, v in cfg.items() if k != "caps"}, indent=2))
    print(f"llama-server: {find_binary('llama-server') or 'NOT FOUND'}")


# ------------------------------------------------------------------ parser
def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = list(sys.argv[1:] if argv is None else argv)
    from .native.cli import dispatch
    handled, argv = dispatch(argv)
    if handled:
        return
    ap = argparse.ArgumentParser(prog="spillway", description="A fast, self-tuning way to run LLMs locally. Uses "
                                 "Spillway's native engine when the model is supported and fits one GPU, else "
                                 "llama.cpp with weights auto-placed across GPU(s), CPU and RAM. "
                                 "--backend native|llama forces one (plan, run, bench, chat).")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def hwargs(p):
        p.add_argument("--gpus", help="comma list of GPU indices to use (default: let Spillway choose)")
        p.add_argument("--cpu-only", action="store_true", help="ignore GPUs")
        p.add_argument("--ram-bw", type=float, help="override RAM bandwidth estimate in GB/s")
        p.add_argument("--model-dirs", help="extra folders (separated by ;) to search for draft/MTP models")

    def planargs(p):
        p.add_argument("model", help="path to .gguf (first part of a split model is fine)")
        hwargs(p)
        p.add_argument("--json", action="store_true")
        p.add_argument("--ctx", type=int, help="context length (default: auto, sized by what it costs)")
        p.add_argument("--ctx-priority", default="balanced", choices=["speed", "balanced", "context"],
                       help="auto context: how much speed to trade for a longer context")
        p.add_argument("--max-ctx", type=int, default=131072, help="upper bound for auto context")
        p.add_argument("--kv", default="auto", help="KV cache type: auto|f16|q8_0|q5_1|q4_0")
        p.add_argument("--assume-empty", action="store_true",
                       help="plan with full VRAM even if other apps are using some right now")
        p.add_argument("--reserve-mb", type=int, default=0, help="extra VRAM to leave free per GPU")
        p.add_argument("--ubatch", type=int)
        p.add_argument("--threads", type=int)
        p.add_argument("--experts", default="auto", choices=["auto", "cache", "static", "mixed"],
                       help="MoE: GPU expert cache, static expert placement, or both")
        p.add_argument("--dense", default="auto", choices=["auto", "ffn", "layers"],
                       help="dense models: split FFN weights or whole layers")
        p.add_argument("--spec", default="auto", choices=["auto", "off", "mtp", "ngram"],
                       help="speculative decoding without tuning (tune tests all options)")
        p.add_argument("--draft", help="small draft model (.gguf) for speculative decoding")
        p.add_argument("--parallel", type=int, default=1, help="server slots (concurrent requests)")
        p.add_argument("--objective", default="decode", choices=["decode", "balanced", "prefill"])
        p.add_argument("--no-pin", action="store_true", help="don't pin CPU threads to physical cores")
        p.add_argument("--no-mmproj", action="store_true",
                       help="do not load the image projector found beside the model (text only, saves VRAM)")
        p.add_argument("--offline", action="store_true",
                       help="never contact the internet (no lookup of published draft models)")

    p = sub.add_parser("hw", help="show detected GPUs, CPU and RAM")
    hwargs(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(f=cmd_hw)

    p = sub.add_parser("doctor", help="check llama.cpp build, drivers and system settings that cost speed")
    p.add_argument("model", nargs="?")
    hwargs(p)
    p.set_defaults(f=cmd_doctor)

    p = sub.add_parser("inspect", help="show model structure (MoE or dense, sizes, MTP)")
    p.add_argument("model")
    p.set_defaults(f=cmd_inspect)

    p = sub.add_parser("plan", help="compute the best placement and print the llama.cpp command")
    planargs(p)
    p.add_argument("--save-script", help="write a .bat/.sh launcher with this exact command")
    p.set_defaults(f=cmd_plan)

    p = sub.add_parser("bench", help="measure the current plan (or saved profile) through llama-server")
    planargs(p)
    p.add_argument("--greedy", action="store_true", help="greedy decoding, the way FLE and most published numbers measure")
    p.add_argument("--replan", action="store_true", help="ignore saved profile")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(f=cmd_bench)

    p = sub.add_parser("check", help="compare answers with drafting on and off (same requests, greedy)")
    planargs(p)
    p.add_argument("--replan", action="store_true", help="ignore saved profile")
    p.set_defaults(f=cmd_check)

    p = sub.add_parser("tune", help="benchmark variants with llama-server and save the fastest as a profile")
    planargs(p)
    p.add_argument("--quick", action="store_true", help="fewer candidates, shorter tests")
    p.add_argument("--greedy", action="store_true", help="measure with greedy decoding (FLE-style numbers)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(f=cmd_tune)

    p = sub.add_parser("run", help="launch llama-server with the fastest settings (measured once on the "
                       "first run, then remembered)")
    planargs(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--tune", action="store_true", help=argparse.SUPPRESS)      # now the default
    p.add_argument("--no-tune", action="store_true",
                   help="do not measure on the first run; start with the planned settings")
    p.add_argument("--tune-budget", type=int, default=180,
                   help="seconds the first run may spend measuring settings (default 180)")
    p.add_argument("--replan", action="store_true", help="ignore saved profile")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the command only")

    p.set_defaults(f=cmd_run)

    sub.add_parser("chat", help="chat in the terminal (spillway chat MODEL [--system S] [--no-think])")
    sub.add_parser("generate", help="raw completion on the native engine (spillway generate MODEL \"prompt\")")

    p = sub.add_parser("fetch-llama", help="download the latest prebuilt llama.cpp for this machine")
    p.add_argument("--dest", help="install folder (default: ./llama.cpp)")
    p.set_defaults(f=cmd_fetch)

    p = sub.add_parser("fetch-draft", help="download a draft model published for this model, if one exists")
    p.add_argument("model")
    p.add_argument("--yes", action="store_true", help="download without asking")
    p.set_defaults(f=cmd_fetch_draft)

    p = sub.add_parser("config", help="show or set where llama.cpp and your models live")
    p.add_argument("--llama-dir")
    p.add_argument("--add-model-dir", help="folder to search for draft / MTP models")
    p.set_defaults(f=cmd_config)

    p = sub.add_parser("engines", help="native engines: show what is installed, pack built ones, install prebuilt ones")
    p.add_argument("action", nargs="?", default="list", choices=["list", "pack", "install"])
    p.add_argument("zip", nargs="?", help="zip file to write (pack) or to read (install)")
    p.set_defaults(f=cmd_engines)

    extra: list[str] = []
    if "--" in argv:                       # everything after a bare -- goes straight to llama-server
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.extra = extra
    try:
        a.f(a)
    except FileNotFoundError as e:
        if os.environ.get("SPILLWAY_DEBUG"):
            raise
        sys.exit(f"error: file not found: {e.filename or e}")
    except (RuntimeError, ValueError, OSError) as e:
        if os.environ.get("SPILLWAY_DEBUG"):
            raise
        sys.exit(f"error: {e}")
    except ModuleNotFoundError as e:
        sys.exit(f"error: the Python package '{e.name}' is missing. Install it with:  "
                 f"\"{sys.executable}\" -m pip install {e.name}")


if __name__ == "__main__":
    main()
