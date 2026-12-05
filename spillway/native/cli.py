"""Native-engine side of the spillway command line.

  spillway plan     MODEL            which backend, which GPU, what context, and why
  spillway run      MODEL [--port]   OpenAI-compatible server (serve is an alias)
  spillway chat     MODEL            interactive chat in the terminal
  spillway generate MODEL "prompt"   one completion (raw text, no chat template)
  spillway bench    MODEL            prefill and decode speed (add --vs-llama to run llama.cpp on the same GPU)

Every command picks the backend itself: the native engine when the model's architecture is supported and it fits on
one GPU, else llama.cpp with tuned placement across GPUs, CPU and RAM. --backend native|llama forces one. Options that
only llama.cpp understands (--kv, --experts, --gpus, ...) also select the llama.cpp backend.

dispatch() is called first by spillway.cli.main: it handles what the native engine will run and hands everything else
back, translated into the llama.cpp side's arguments.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

from .. import __version__  # noqa: E402
from . import planner  # noqa: E402

NATIVE_CMDS = ("plan", "run", "serve", "chat", "generate", "bench")
SHARED_CMDS = ("plan", "run", "serve", "bench")      # these also exist on the llama.cpp side


class NativeLoadFailed(Exception):
    """The native engine could not load the model (the caller falls back to llama.cpp unless native was forced)."""


def _load(a, choice):
    from .runtime import Model
    print(f"loading {Path(a.model).name} on GPU {choice.gpu} ({choice.gpu_name}) ...", flush=True)
    try:
        m = Model(a.model, ctx=a.ctx, gpu=choice.gpu)   # ctx 0: the engine sizes it to the VRAM it actually has
    except Exception as ex:
        raise NativeLoadFailed(str(ex) or type(ex).__name__) from ex
    i = m.engine.info
    print(f"ready in {m.load_s:.1f} s: {i['weights_gib']:.1f} GiB on {i['device_name']}, context {i['ctx']}", flush=True)
    return m


# ------------------------------------------------------------------ commands (native backend)
def cmd_plan(a, c):
    print(json.dumps(c.to_dict(), indent=2) if a.json else c.describe())


def cmd_serve(a, c):
    print(c.describe(), flush=True)
    from .server import serve
    m = _load(a, c)
    serve(m, a.host, a.port, a.alias)


def _chat_http(port: int, messages: list, think: bool):
    body = {"messages": messages, "stream": True, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"][0]["delta"]
            if ch.get("reasoning_content"):
                yield "reasoning", ch["reasoning_content"]
            if ch.get("content"):
                yield "content", ch["content"]


def cmd_chat(a, c):
    print(c.describe(), flush=True)
    proc = model = None
    if c.backend == "llama":
        port = 8095
        proc = subprocess.Popen([sys.executable, "-m", "spillway", "run", a.model, "--backend", "llama", "--port", str(port),
                                 "--quiet"], cwd=str(planner.ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(900):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                if proc.poll() is not None:
                    raise SystemExit("llama.cpp server exited during startup (try: spillway doctor)")
                time.sleep(1)
    else:
        model = _load(a, c)
    think = not a.no_think
    sys_msg = [{"role": "system", "content": a.system}] if a.system else []
    hist: list = []
    print("type a message. /reset clears history, /think toggles reasoning, /exit quits.\n")
    try:
        while True:
            try:
                q = input("> ").strip()
            except EOFError:
                break
            if not q:
                continue
            if q in ("/exit", "/quit"):
                break
            if q == "/reset":
                hist = []
                print("(history cleared)")
                continue
            if q == "/think":
                think = not think
                print(f"(reasoning {'on' if think else 'off'})")
                continue
            hist.append({"role": "user", "content": q})
            msgs = sys_msg + hist
            answer, kind_prev = [], None
            t0 = time.time()
            if model:
                from .runtime import Stats
                st = Stats()
                with model.lock:
                    it = model.chat_stream(msgs, enable_thinking=think, max_tokens=a.max_tokens, stats=st)
                    for kind, txt in it:
                        if kind != kind_prev:
                            sys.stdout.write("\x1b[2m" if kind == "reasoning" else "\x1b[0m")
                            kind_prev = kind
                        sys.stdout.write(txt)
                        sys.stdout.flush()
                        if kind == "content":
                            answer.append(txt)
                print(f"\x1b[0m\n[{st.gen_tokens} tokens, {st.decode_tps:.1f} tok/s decode, "
                      f"prompt {st.prompt_tokens - st.reused_tokens} new + {st.reused_tokens} reused at "
                      f"{st.prefill_tps:.0f} tok/s]\n")
            else:
                for kind, txt in _chat_http(8095, msgs, think):
                    if kind != kind_prev:
                        sys.stdout.write("\x1b[2m" if kind == "reasoning" else "\x1b[0m")
                        kind_prev = kind
                    sys.stdout.write(txt)
                    sys.stdout.flush()
                    if kind == "content":
                        answer.append(txt)
                print(f"\x1b[0m\n[{time.time() - t0:.1f} s]\n")
            hist.append({"role": "assistant", "content": "".join(answer).strip()})
    finally:
        if proc:
            proc.terminate()
        if model:
            model.close()


def cmd_generate(a, c):
    m = _load(a, c)
    from .runtime import Sampling, Stats
    s = Sampling.from_meta(m.meta) if a.temperature is None else Sampling(temperature=a.temperature)
    st = Stats()
    with m.lock:
        for txt in m.stream(m.tok.encode(a.prompt), max_tokens=a.max_tokens, sampling=s, stats=st):
            sys.stdout.write(txt)
            sys.stdout.flush()
    print(f"\n[{st.gen_tokens} tokens, {st.decode_tps:.1f} tok/s decode, prefill {st.prefill_tps:.0f} tok/s]")
    m.close()


def cmd_bench(a, c):
    from .bench import run_bench
    run_bench(a)


# ------------------------------------------------------------------ parser and dispatch
def _parser():
    ap = argparse.ArgumentParser(prog="spillway", description="Spillway: a fast, self-tuning way to run LLMs locally.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("model", help="path to a .gguf file")
        p.add_argument("--ctx", type=int, default=0, help="context length (default: sized to free VRAM)")
        p.add_argument("--gpu", type=int, help="GPU index (nvidia-smi numbering); default: fastest GPU with room")

    p = sub.add_parser("plan"); common(p); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_plan)
    for name in ("run", "serve"):
        p = sub.add_parser(name); common(p)
        p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8080)
        p.add_argument("--alias", help="model id reported by /v1/models"); p.add_argument("--quiet", action="store_true")
        p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("chat", help="chat in the terminal"); common(p)
    p.add_argument("--system", help="system prompt"); p.add_argument("--no-think", action="store_true")
    p.add_argument("--max-tokens", type=int, default=8192); p.set_defaults(fn=cmd_chat)
    p = sub.add_parser("generate", help="raw completion of a prompt"); common(p)
    p.add_argument("prompt"); p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float); p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("bench"); common(p)
    p.add_argument("--vs-llama", action="store_true", help="also run llama-bench on the same GPU")
    p.add_argument("--prompt", type=int, default=512); p.add_argument("--gen", type=int, default=128)
    p.set_defaults(fn=cmd_bench)
    return ap


def _to_llama(argv: list[str]) -> list[str]:
    """The same request in the llama.cpp side's arguments."""
    out, i = ["run" if argv[0] == "serve" else argv[0]], 1
    while i < len(argv):
        t = argv[i]
        if t == "--gpu" and i + 1 < len(argv):
            out += ["--gpus", argv[i + 1]]; i += 2
        elif t in ("--alias", "--prompt", "--gen") and i + 1 < len(argv):
            i += 2
        elif t == "--vs-llama":
            i += 1
        else:
            out.append(t); i += 1
    return out


def dispatch(argv: list[str]):
    """Returns (True, None) when the command ran here, else (False, argv for the llama.cpp side)."""
    if not argv or argv[0] not in NATIVE_CMDS:
        return False, argv
    cmd, forced, rest, i = argv[0], None, [], 1
    while i < len(argv):                           # pull out --backend
        t = argv[i]
        if t == "--backend" and i + 1 < len(argv):
            forced = argv[i + 1]; i += 2
        elif t.startswith("--backend="):
            forced = t.split("=", 1)[1]; i += 1
        else:
            rest.append(t); i += 1
    if forced == "spillway":
        forced = "llama"
    if forced not in (None, "native", "llama"):
        raise SystemExit("--backend must be native or llama")
    argv = [cmd] + rest
    shared = cmd in SHARED_CMDS
    if shared and (forced == "llama" or "--" in rest or any(x in ("-h", "--help") for x in rest)):
        return False, _to_llama(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.name == "nt":
        os.system("")   # enable ANSI colors in the Windows console
    ap = _parser()
    if shared:
        try:
            a, unknown = ap.parse_known_args(argv)
        except SystemExit:
            return False, _to_llama(argv)          # let the llama.cpp side report the usage error
    else:
        a, unknown = ap.parse_args(argv), []
    if not Path(a.model).exists():
        if shared:
            return False, _to_llama(argv)
        raise SystemExit(f"model not found: {a.model}")
    try:
        c = planner.choose(a.model, ctx=a.ctx, gpu=a.gpu, backend=None if unknown else forced)
    except SystemExit:
        raise
    except Exception as ex:                         # unreadable file and the like: llama.cpp side reports it
        if shared:
            return False, _to_llama(argv)
        raise SystemExit(f"cannot read {a.model}: {ex}")
    if cmd == "generate" and c.backend != "native":
        raise SystemExit(f"generate needs the native engine: {c.reason}")
    if shared and (unknown or c.backend == "llama"):
        if forced == "native":
            raise SystemExit(f"--backend native does not take these options: {' '.join(unknown)}")
        if c.backend == "native":
            print(f"note: llama.cpp options given ({' '.join(unknown)}), so this runs on the llama.cpp backend. "
                  f"Without them it would use the native engine.", flush=True)
        elif not getattr(a, "json", False) and not getattr(a, "quiet", False):
            print(f"backend: llama.cpp with tuned placement\nwhy: {c.reason}\n", flush=True)
        return False, _to_llama(argv)
    if c.backend == "native" and forced != "native" and cmd in ("run", "serve", "chat"):
        from . import selfcheck                      # first use on this machine: checked once in a separate process
        ok, why = selfcheck.ensure(a.model, c.gpu, c.gpu_name, quiet=bool(getattr(a, "quiet", False)))
        if not ok:
            print(f"using llama.cpp for this model: {why}", flush=True)
            if shared:
                return False, _to_llama(argv)
            c = planner.Choice("llama", why)
    try:
        a.fn(a, c)
    except NativeLoadFailed as ex:
        if forced == "native" or not shared:
            raise SystemExit(f"the native engine could not load this model: {ex}")
        from . import selfcheck
        selfcheck.block(a.model, c.gpu_name, f"load failed: {ex}")
        print(f"the native engine could not load this model ({str(ex)[:160]}); using llama.cpp instead", flush=True)
        return False, _to_llama(argv)
    return True, None
