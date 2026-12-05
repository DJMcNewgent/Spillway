"""Chat format for model files that carry no chat template.

A GGUF file normally stores its chat template. Some conversions and home made fine tunes do not,
and llama.cpp then falls back to ChatML. A model that does not have the ChatML markers as real
tokens writes them out as plain text and never stops (found by the zero touch audit, 2026-12-04:
two Mistral 7B fine tunes answered "... Paris.\\n<|im_end|>\\n<|im_start|>user").

The file cannot tell us which format its author trained on, so Spillway tries the plausible ones
once, on the first run, with a question whose answer is known, and keeps the first format under
which the model answers and stops by itself. The choice is remembered per file.
"""
from __future__ import annotations

import functools
import json
import os
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent / "templates"
from .paths import ROOT as _ROOT

STATE = _ROOT / "cache" / "template_choice.json"

# (name, template file, tokens that must all be in the vocabulary)
FAMILIES = [
    ("chatml", "chatml.jinja", ["<|im_start|>", "<|im_end|>"]),
    ("llama3", "llama3.jinja", ["<|start_header_id|>", "<|eot_id|>"]),
    ("gemma", "gemma.jinja", ["<start_of_turn>", "<end_of_turn>"]),
    ("phi3", "phi3.jinja", ["<|user|>", "<|assistant|>", "<|end|>"]),
    ("mistral", "mistral.jinja", ["[INST]", "[/INST]"]),
]
# ChatML written as plain text, for fine tunes trained that way: the end marker is not a token,
# so generation has to be stopped on the text itself.
CHATML_TEXT = ("chatml as text", ["--chat-template-file", str(TEMPLATES / "chatml.jinja"),
                                  "-r", "<|im_end|>"])      # one -r only: llama-server keeps just the last


def _has_token(buf: bytes, tok: str) -> bool:
    """True when the header holds this exact string (GGUF strings are stored as u64 length + bytes)."""
    b = tok.encode("utf-8")
    return (struct.pack("<Q", len(b)) + b) in buf


def _key(model_path: str) -> str:
    st = os.stat(model_path)
    return f"{os.path.abspath(model_path)}|{st.st_size}|{int(st.st_mtime)}"


@functools.lru_cache(maxsize=64)
def candidates(model_path: str) -> tuple:
    """((name, extra llama-server args), ...) to try, best guess first. Empty when the file has a template."""
    try:
        from .model import read_header_kv
        kv = read_header_kv(model_path)
        if kv.get("tokenizer.chat_template"):
            return ()
        with open(model_path, "rb") as f:
            buf = f.read(96 * 1024 * 1024)
    except (OSError, ValueError):
        return ()
    out = []
    for name, fname, toks in FAMILIES:
        if all(_has_token(buf, t) for t in toks):
            out.append((name, ["--chat-template-file", str(TEMPLATES / fname)]))
    if not out and kv.get("tokenizer.ggml.model") == "llama":
        # Llama 2 and Mistral v0.1 files have no marker tokens at all ("[INST]" is plain text there)
        out.append(("mistral", ["--chat-template-file", str(TEMPLATES / "mistral.jinja")]))
    if not any(n == "chatml" for n, _ in out):
        out.append(CHATML_TEXT)
    return tuple((n, tuple(a)) for n, a in out)


def _load() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def chosen(model_path: str) -> str | None:
    try:
        return _load().get(_key(model_path))
    except OSError:
        return None


def args(model_path: str) -> list[str]:
    """Extra llama-server arguments for this file (empty when it has its own template)."""
    c = candidates(model_path)
    if not c:
        return []
    name = chosen(model_path)
    for n, a in c:
        if n == name:
            return list(a)
    return list(c[0][1])


def _ask(port: int, timeout: float = 120) -> tuple[str, str]:
    body = {"messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
            "max_tokens": 64, "temperature": 0.0, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    return (ch["message"].get("content") or ""), ch.get("finish_reason") or ""


def choose(server: str, settings: dict, model_path: str, caps: dict, quiet: bool = False) -> str | None:
    """Try each candidate format once and remember the first under which the model answers a known
    question and stops by itself. Returns the chosen name (None when the file has a template)."""
    c = candidates(model_path)
    if not c:
        return None
    if chosen(model_path):
        return chosen(model_path)
    from .bench import _free_port, _healthy
    from .llama import render_args
    if not quiet:
        print(f"{os.path.basename(model_path)} has no chat template of its own. Checking which chat format it "
              f"answers in ({len(c)} to try, one time only) ...", flush=True)
    pick_name = c[-1][0]                     # if nothing passes, the last one at least always stops
    for name, extra in c:
        port = _free_port()
        s = dict(settings, extra_args=list(extra) + [x for x in (settings.get("extra_args") or [])])
        argv = [server] + render_args(s, model_path, caps) + ["--host", "127.0.0.1", "--port", str(port)]
        env = dict(os.environ, **(settings.get("env") or {}))
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        ok = False
        try:
            t0 = time.time()
            while not _healthy(port) and proc.poll() is None and time.time() - t0 < 1800:
                time.sleep(1.0)
            if proc.poll() is None and _healthy(port):
                text, fin = _ask(port)
                ok = (fin == "stop" and "paris" in text.lower() and len(text) < 200
                      and "<|" not in text and "[INST]" not in text)
                if not quiet:
                    print(f"   {name}: {'answers and stops' if ok else 'does not stop cleanly'}", flush=True)
        except Exception:
            ok = False
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        if ok:
            pick_name = name
            break
    d = _load()
    d[_key(model_path)] = pick_name
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(d, indent=1), encoding="utf-8")
    except OSError:
        pass
    if not quiet:
        print(f"   using the {pick_name} format for this model from now on.", flush=True)
    return pick_name


def note(model_path: str) -> str | None:
    """One plain sentence for the user once a format is chosen, else None."""
    name = chosen(model_path) if candidates(model_path) else None
    if not name:
        return None
    return f"{os.path.basename(model_path)} has no chat template of its own; using the {name} format."
