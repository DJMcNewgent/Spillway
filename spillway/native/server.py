"""OpenAI-compatible HTTP server for the native engine (stdlib only).

POST /v1/chat/completions   (stream or not; reasoning goes to reasoning_content like llama.cpp;
                             tools -> tool_calls; response_format json_object / json_schema -> grammar-held JSON)
POST /v1/completions
GET  /v1/models, /health
"""
from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import re

from .grammar import Grammar
from .runtime import Model, Sampling, Stats
import os, socket, subprocess, sys, tempfile, urllib.error, urllib.request  # noqa: E401,E402
from pathlib import Path  # noqa: E402


def _has_image(body) -> bool:
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "input_image") for p in c):
            return True
    return False


def _too_long(model, side, body) -> bool:
    """True when the chat prompt (plus a little room to answer) cannot fit the native engine's context."""
    ctx = side.ctx
    if ctx <= 0:
        return False
    msgs = body.get("messages") or []
    chars = len(json.dumps(body.get("tools") or "")) + sum(len(c) if isinstance(c, str) else sum(len(p.get("text", "")) for p in c if isinstance(p, dict)) if isinstance(c, list) else 0
                                                        for c in (m.get("content") for m in msgs))
    if chars < ctx * 1.5:                       # nowhere near: no need to count tokens
        return False
    try:
        flat = [{**m, "content": "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict)) if isinstance(m.get("content"), list) else m.get("content")} for m in msgs]
        n = len(model.tok.encode(model.chat.render(flat, tools=body.get("tools") or None)))
    except Exception:
        n = int(chars / 3.5)
    return n + 64 > ctx


class ImageSide:
    """Requests with images go to llama.cpp, which has the vision encoder: the native engine gives up the card, a
    llama.cpp server for the same model starts on a spare port and takes the request. The next request without an
    image brings the native engine back. Both engines do not fit on the card together. All calls under model.lock."""

    def __init__(self, model):
        self.model, self.proc, self.port = model, None, 0
        self.log = Path(tempfile.gettempdir()) / "spillway_image_side.log"
        self.usable = os.environ.get("SPILLWAY_IMAGE_SWAP", "1") != "0" and any(Path(model.path).parent.glob("mmproj*.gguf"))
        # prompts beyond the native context are handed over the same way (the tokenizer stays loaded while the engine is away)
        self.long_ok = os.environ.get("SPILLWAY_LONG_SWAP", "1") != "0"
        self.ctx = model.engine.ctx if model.engine is not None else 0

    @property
    def active(self):
        return self.proc is not None

    def to_llama(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self.proc = None
        self.model.suspend()
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        print("an image or a prompt beyond the native context: switching to llama.cpp for it", flush=True)
        self.proc = subprocess.Popen([sys.executable, "-m", "spillway", "run", self.model.path, "--backend", "llama", "--port", str(self.port)],
                                     cwd=str(Path(__file__).resolve().parents[2]), stdout=open(self.log, "w"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 900 and self.proc.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                print(f"llama.cpp ready after {time.time() - t0:.0f} s", flush=True)
                return
            except Exception:
                time.sleep(0.5)
        self.to_native()
        raise ValueError(f"llama.cpp did not start for the image request (log: {self.log})")

    def stop(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        if sys.platform == "win32":                 # the whole tree: spillway run starts llama-server under it
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            p.terminate()
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()

    def to_native(self):
        self.stop()
        t0 = time.time()
        self.model.resume()
        print(f"back on the native engine after {time.time() - t0:.0f} s", flush=True)

TOOL_OPENS = ("<tool_call>", "<|tool_call>")
G_OPEN, G_CLOSE, G_QUOTE = "<|tool_call>", "<tool_call|>", '<|"|>'


def _gemma_value(s: str, i: int):
    """One value of Gemma's call syntax at s[i:] -> (python value, index after it). Objects have bare keys, text sits
    between <|"|> marks, the rest is as in JSON."""
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if s.startswith(G_QUOTE, i):
        j = s.find(G_QUOTE, i + len(G_QUOTE))
        if j < 0:
            raise ValueError("open text")
        return s[i + len(G_QUOTE):j], j + len(G_QUOTE)
    if s[i:i + 1] == "{":
        out, i = {}, i + 1
        while True:
            while i < len(s) and s[i] in " \n\t,":
                i += 1
            if s[i:i + 1] == "}":
                return out, i + 1
            if s.startswith(G_QUOTE, i):
                key, i = _gemma_value(s, i)
            else:
                j = s.index(":", i)
                key, i = s[i:j].strip().strip('"'), j
            if s[i:i + 1] != ":":
                raise ValueError("no colon")
            out[key], i = _gemma_value(s, i + 1)
    if s[i:i + 1] == "[":
        out, i = [], i + 1
        while True:
            while i < len(s) and s[i] in " \n\t,":
                i += 1
            if s[i:i + 1] == "]":
                return out, i + 1
            v, i = _gemma_value(s, i)
            out.append(v)
    if s[i:i + 1] == '"':                     # a plain JSON string, should the model write one
        v, j = json.JSONDecoder().raw_decode(s, i)
        return v, j
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    word = s[i:j].strip()
    if not word:
        raise ValueError("empty value")
    try:
        return json.loads(word), j
    except ValueError:
        return word, j


def parse_gemma_tool_calls(text: str):
    calls, rest, i = [], [], 0
    while True:
        a = text.find(G_OPEN, i)
        if a < 0:
            rest.append(text[i:])
            break
        rest.append(text[i:a])
        b = a + len(G_OPEN)
        try:
            if not text.startswith("call:", b):
                raise ValueError("no call")
            c = text.index("{", b)
            name = text[b + 5:c].strip()
            args, e = _gemma_value(text, c)
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
            i = e + len(G_CLOSE) if text.startswith(G_CLOSE, e) else e
        except (ValueError, IndexError):          # not a call we can read: leave it in the text
            rest.append(text[a:])
            break
    return calls, "".join(rest).strip() if calls else text
_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_TOOL_XML_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(text: str):
    """Tool calls in the text (Qwen or Gemma style) -> (OpenAI tool_calls list, the text without them)."""
    if G_OPEN in text:
        return parse_gemma_tool_calls(text)
    calls = []
    for m in _TOOL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            continue
        args = obj.get("arguments", {})
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": obj.get("name", ""),
                                   "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    for m in _TOOL_XML_RE.finditer(text):     # <tool_call><function=name><parameter=key>value</parameter>...</function></tool_call>
        args = {}
        for p in _PARAM_RE.finditer(m.group(2)):
            v = p.group(2).strip("\n")
            try:
                args[p.group(1)] = json.loads(v)
            except ValueError:
                args[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    rest = _TOOL_XML_RE.sub("", _TOOL_RE.sub("", text)).strip() if calls else text
    return calls, rest


def _sampling(model: Model, body: dict) -> Sampling:
    d = model.defaults
    return Sampling(
        temperature=float(body.get("temperature", d.temperature)),
        top_k=int(body.get("top_k", d.top_k)),
        top_p=float(body.get("top_p", d.top_p)),
        min_p=float(body.get("min_p", d.min_p)),
        seed=int(body.get("seed") or 0),
    )


def _stops(body):
    s = body.get("stop")
    return [s] if isinstance(s, str) else list(s or [])


def _thinking(body) -> bool:
    kw = body.get("chat_template_kwargs") or {}
    if "enable_thinking" in kw:
        return bool(kw["enable_thinking"])
    if body.get("reasoning_effort") in ("none", "minimal"):
        return False
    return bool(body.get("enable_thinking", True))


def make_handler(model: Model, alias: str, side=None):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"status": "ok"})
            if self.path.startswith("/v1/models"):
                return self._json(200, {"object": "list", "data": [{"id": alias, "object": "model", "owned_by": "spillway",
                                                                     "meta": {**model.info, "backend": "llama.cpp (image or long prompt)" if side is not None and side.active else "native"}}]})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception as ex:
                return self._json(400, {"error": {"message": f"bad JSON: {ex}"}})
            try:
                if side is not None:
                    if self.path.startswith("/v1/chat/completions") and ((side.usable and _has_image(body)) or (side.long_ok and _too_long(model, side, body))):
                        return self._chat_llama(body)
                    if side.active:
                        with model.lock:
                            side.to_native()
                if self.path.startswith("/v1/chat/completions"):
                    return self._chat(body)
                if self.path.startswith("/v1/completions") or self.path.startswith("/completion"):
                    return self._complete(body)
            except ValueError as ex:
                return self._json(400, {"error": {"message": str(ex)}})
            self._json(404, {"error": {"message": "not found"}})

        # -------------------------------------------------------- streaming helpers
        def _sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def _sse(self, obj):
            data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _sse_end(self):
            self._sse(b"[DONE]")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        @staticmethod
        def _usage(st: Stats):
            return {"prompt_tokens": st.prompt_tokens, "completion_tokens": st.gen_tokens,
                    "total_tokens": st.prompt_tokens + st.gen_tokens,
                    "timings": {"prompt_n": st.prompt_tokens - st.reused_tokens, "cached_n": st.reused_tokens,
                                "prompt_per_second": round(st.prefill_tps, 1), "predicted_n": st.gen_tokens,
                                "predicted_per_second": round(st.decode_tps, 1), "forced_n": st.forced_tokens}}

        # -------------------------------------------------------- endpoints
        def _chat_llama(self, body):
            with model.lock:
                side.to_llama()
                req = urllib.request.Request(f"http://127.0.0.1:{side.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    r = urllib.request.urlopen(req, timeout=3600)
                except urllib.error.HTTPError as ex:
                    try:
                        return self._json(ex.code, json.loads(ex.read() or b"{}"))
                    except ValueError:
                        return self._json(ex.code, {"error": {"message": "llama.cpp refused the request"}})
                if not body.get("stream"):
                    return self._json(200, json.loads(r.read()))
                self._sse_start()
                try:
                    for line in r:
                        line = line.strip()
                        if line == b"data: [DONE]":
                            break
                        if line.startswith(b"data: "):
                            self._sse(line[6:])
                except (BrokenPipeError, ConnectionResetError):
                    r.close()
                    return
                return self._sse_end()

        def _chat(self, body):
            msgs = body.get("messages") or []
            for m in msgs:
                if isinstance(m.get("content"), list):   # OpenAI content parts: keep the text
                    m["content"] = "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict))
                for tc in m.get("tool_calls") or []:     # templates want the arguments as an object
                    fn = tc.get("function") or {}
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except ValueError:
                            pass
            names = {tc.get("id"): (tc.get("function") or {}).get("name") for m in msgs for tc in m.get("tool_calls") or []}
            for m in msgs:                               # a tool result needs its function's name for some templates
                if m.get("role") == "tool" and not m.get("name") and names.get(m.get("tool_call_id")):
                    m["name"] = names[m["tool_call_id"]]
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
            stream = bool(body.get("stream"))
            tools = body.get("tools") or None
            if body.get("tool_choice") == "none":
                tools = None
            grammar = Grammar.from_response_format(body.get("response_format"))
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            st = Stats()
            with model.lock:
                gen = model.chat_stream(msgs, enable_thinking=_thinking(body), tools=tools, grammar=grammar,
                                        max_tokens=max_tokens, sampling=_sampling(model, body), stop=_stops(body), stats=st)
                if stream:
                    self._sse_start()
                    base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": alias}
                    self._sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                    held = ""                            # with tools: text is held back from the first possible <tool_call>
                    try:
                        for kind, txt in gen:
                            if kind == "reasoning":
                                self._sse({**base, "choices": [{"index": 0, "delta": {"reasoning_content": txt}, "finish_reason": None}]})
                                continue
                            if tools:
                                held += txt
                                if any(o in held for o in TOOL_OPENS):
                                    continue
                                cut = len(held)
                                for o in TOOL_OPENS:
                                    for k in range(min(len(o) - 1, len(held)), 0, -1):
                                        if o.startswith(held[-k:]):
                                            cut = min(cut, len(held) - k)
                                            break
                                txt, held = held[:cut], held[cut:]
                            if txt:
                                self._sse({**base, "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}]})
                    except (BrokenPipeError, ConnectionResetError):
                        gen.close()
                        return
                    finish = st.finish
                    if tools and held:
                        calls, rest = parse_tool_calls(held)
                        if rest:
                            self._sse({**base, "choices": [{"index": 0, "delta": {"content": rest}, "finish_reason": None}]})
                        if calls:
                            finish = "tool_calls"
                            self._sse({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]},
                                                            "finish_reason": None}]})
                    self._sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                               "usage": self._usage(st)})
                    return self._sse_end()
                content, reasoning = [], []
                for kind, txt in gen:
                    (reasoning if kind == "reasoning" else content).append(txt)
            text, finish = "".join(content), st.finish
            msg = {"role": "assistant", "content": text}
            if tools:
                calls, rest = parse_tool_calls(text)
                if calls:
                    msg["content"] = rest or None
                    msg["tool_calls"] = calls
                    finish = "tool_calls"
            if reasoning:
                msg["reasoning_content"] = "".join(reasoning)
            self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": alias,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": self._usage(st)})

        def _complete(self, body):
            prompt = body.get("prompt", "")
            ids = prompt if isinstance(prompt, list) and all(isinstance(x, int) for x in prompt) \
                else model.tok.encode(prompt if isinstance(prompt, str) else "".join(prompt))
            max_tokens = int(body.get("max_tokens") or body.get("n_predict") or 256)
            st = Stats()
            cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
            with model.lock:
                gen = model.stream(ids, max_tokens=max_tokens, sampling=_sampling(model, body), stop=_stops(body), stats=st)
                if body.get("stream"):
                    self._sse_start()
                    base = {"id": cid, "object": "text_completion", "created": created, "model": alias}
                    try:
                        for txt in gen:
                            self._sse({**base, "choices": [{"index": 0, "text": txt, "finish_reason": None}]})
                    except (BrokenPipeError, ConnectionResetError):
                        gen.close()
                        return
                    self._sse({**base, "choices": [{"index": 0, "text": "", "finish_reason": st.finish}], "usage": self._usage(st)})
                    return self._sse_end()
                text = "".join(gen)
            self._json(200, {"id": cid, "object": "text_completion", "created": created, "model": alias,
                             "choices": [{"index": 0, "text": text, "finish_reason": st.finish}], "usage": self._usage(st)})

    return H


def serve(model: Model, host: str = "127.0.0.1", port: int = 8080, alias: str | None = None):
    alias = alias or model.name
    side = ImageSide(model)
    httpd = ThreadingHTTPServer((host, port), make_handler(model, alias, side))
    httpd.daemon_threads = True
    print(f"OpenAI-compatible API: http://{host}:{port}/v1  (model id: {alias})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        side.stop()
        httpd.server_close()
