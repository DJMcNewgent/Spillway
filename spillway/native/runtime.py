"""A loaded model: engine + tokenizer + chat template, with prompt reuse and streaming generation."""
from __future__ import annotations

import os
import queue
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # CUDA device numbers match nvidia-smi and llama.cpp

from . import gguf_meta  # noqa: E402
from .chat import ChatFormat, ReasoningSplitter  # noqa: E402
from .engine import Engine  # noqa: E402
from .tokenizer import StreamDecoder, Tokenizer  # noqa: E402


@dataclass
class Sampling:
    temperature: float = 1.0
    top_k: int = 20
    top_p: float = 0.95
    min_p: float = 0.0
    seed: int = 0

    @classmethod
    def from_meta(cls, meta):
        s = cls()
        s.temperature = float(meta.get("general.sampling.temp", s.temperature))
        s.top_k = int(meta.get("general.sampling.top_k", s.top_k))
        s.top_p = float(meta.get("general.sampling.top_p", s.top_p))
        s.min_p = float(meta.get("general.sampling.min_p", s.min_p))
        return s


@dataclass
class Stats:
    prompt_tokens: int = 0
    reused_tokens: int = 0
    gen_tokens: int = 0
    forced_tokens: int = 0       # structured output: tokens the grammar forced (written without sampling)
    prefill_s: float = 0.0
    decode_s: float = 0.0
    finish: str = "length"

    @property
    def prefill_tps(self):
        n = self.prompt_tokens - self.reused_tokens
        return n / self.prefill_s if self.prefill_s > 0 else 0.0

    @property
    def decode_tps(self):
        return self.gen_tokens / self.decode_s if self.decode_s > 0 else 0.0


class Model:
    def __init__(self, path: str, ctx: int = 0, gpu: int = -1):
        self.path = path
        t0 = time.time()
        self.meta = gguf_meta.read(path, tensors=False)
        self.tok = Tokenizer(self.meta)
        self.chat = ChatFormat(self.meta, self.tok)
        self._ctx, self._gpu = ctx, -1 if gpu is None else gpu
        self.engine = Engine(path, ctx=ctx, device=self._gpu)
        self.info = dict(self.engine.info)
        # burst decode: text the model copies from its context is verified many tokens per pass (SPILLWAY_SPEC=0 turns it off)
        self.engine.set_spec(os.environ.get("SPILLWAY_SPEC", "1") != "0")
        self.defaults = Sampling.from_meta(self.meta)
        self.name = self.meta.get("general.name") or os.path.basename(path)
        self.load_s = time.time() - t0
        self.lock = threading.Lock()
        self.ckpts: dict[int, list[int]] = {}
        self.next_slot = 0
        self.turn_id = self.tok.id_of("<|im_start|>")
        if self.turn_id is None:
            self.turn_id = self.tok.id_of("<|turn>")              # Gemma 4
        self._store_init()

    def suspend(self):
        """Give the GPU back (another backend takes a request this engine cannot). Caller holds self.lock."""
        if self.engine is not None:
            self.engine.close()
            self.engine = None
        self.ckpts = {}

    def resume(self):
        if self.engine is None:
            self.engine = Engine(self.path, ctx=self._ctx, device=self._gpu)
            self.engine.set_spec(os.environ.get("SPILLWAY_SPEC", "1") != "0")
            self.info = dict(self.engine.info)
            self.ckpts, self.next_slot = {}, 0
            self._store_init()

    # Draft store: what the model wrote in earlier requests is kept as token ids (per model file, on disk), so a later
    # request that produces the same text again (a repeated tool call, boilerplate, a retried answer) is drafted from
    # it and verified many tokens per pass. Output is unchanged. SPILLWAY_STORE=0 turns it off; the files live in
    # <Spillway>/cache/drafts (or SPILLWAY_CACHE) and can be deleted at any time.
    STORE_FILE_MAX, STORE_FILE_KEEP, STORE_MIN_RUN = 3_000_000, 2_000_000, 16

    def _store_init(self):
        self.store_path = None
        if os.environ.get("SPILLWAY_STORE", "1") == "0":
            return
        try:
            root = Path(os.environ.get("SPILLWAY_CACHE") or Path(__file__).resolve().parents[2] / "cache")
            d = root / "drafts"
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{Path(self.path).stem}.{os.path.getsize(self.path)}.i32"
            if p.exists():
                a = array("i")
                with open(p, "rb") as f:
                    a.fromfile(f, p.stat().st_size // 4)
                if len(a) > self.STORE_FILE_MAX:           # keep the newest part, cut at a run boundary
                    a = a[len(a) - self.STORE_FILE_KEEP:]
                    cut = next((i for i, t in enumerate(a) if t < 0), -1)
                    a = a[cut + 1:]
                    with open(p, "wb") as f:
                        a.tofile(f)
                self.engine.store_add(a.tolist())
            self.store_path = p
        except OSError:
            self.store_path = None

    def _remember(self, toks: list[int]):
        if self.store_path is None or len(toks) < self.STORE_MIN_RUN:
            return
        try:
            self.engine.store_add(toks)
            with open(self.store_path, "ab") as f:
                array("i", list(toks) + [-1]).tofile(f)
        except OSError:
            pass

    def _prepare(self, ids: list[int], st: Stats):
        """Run the prompt, reusing as much computed state as possible: the live state if it is a prefix of the prompt,
        else the longest saved checkpoint that is. A new checkpoint is taken at the start of the final turn header
        (the last <|im_start|>), which is where the next request in the same conversation will diverge."""
        e = self.engine
        t0 = time.perf_counter()

        def is_prefix(p):
            return 0 < len(p) < len(ids) and ids[:len(p)] == p

        # A checkpoint holds the recurrent state only; the attention cache below its position is assumed to still be
        # in place. Feeding this prompt overwrites the cache from the point where it leaves a checkpoint's tokens, so a
        # checkpoint that is not a prefix of this prompt stops being valid now (using it later would attend to this
        # conversation's tokens: wrong answers after switching between two conversations).
        self.ckpts = {k: v for k, v in self.ckpts.items() if ids[:len(v)] == v}
        base = e.tokens if is_prefix(e.tokens) else None
        slot = None
        for k, toks in self.ckpts.items():
            if is_prefix(toks) and (base is None or len(toks) > len(base)):
                base, slot = toks, k
        if base is None:
            e.reset()
            done = 0
        else:
            done = len(base)
            if slot is not None:
                try:
                    e.restore(slot, base)
                except Exception:              # the engine no longer holds that position (its window cache slid past it)
                    e.reset()
                    done = 0
        st.reused_tokens = done
        cut = done
        if self.turn_id is not None:
            for i in range(len(ids) - 1, done, -1):
                if ids[i] == self.turn_id:
                    cut = i
                    break
        if cut > done:
            e.feed(ids[done:cut], logits=False)
            k = self.next_slot
            self.ckpts[k] = e.checkpoint(k)
            self.next_slot = (k + 1) % 2
        e.feed(ids[cut:])
        st.prefill_s = time.perf_counter() - t0

    def stream(self, ids: list[int], max_tokens: int = 1024, sampling: Sampling | None = None,
               stop: list[str] | None = None, stats: Stats | None = None):
        """Yields text pieces. Fills stats. Caller must hold self.lock."""
        s = sampling or self.defaults
        st = stats if stats is not None else Stats()
        st.prompt_tokens = len(ids)
        room = self.engine.ctx - len(ids) - 1
        if room <= 0:
            raise ValueError(f"prompt has {len(ids)} tokens; context is {self.engine.ctx}")
        max_tokens = min(max_tokens, room)
        self._prepare(ids, st)
        dec = StreamDecoder(self.tok)
        stop = [x for x in (stop or []) if x]
        keep = max((len(x) - 1 for x in stop), default=0)
        held = ""
        e = self.engine
        q: queue.Queue = queue.Queue()
        halt = threading.Event()
        made: list[int] = []

        def on_token(t):                 # runs on the engine thread, inside the C generate loop
            q.put(t)
            return halt.is_set()

        def run():
            try:
                e.generate(max_tokens, temperature=s.temperature, top_k=s.top_k, top_p=s.top_p, min_p=s.min_p,
                           seed=s.seed, stop=self.chat.stop_ids, on_token=on_token)
            except Exception as ex:      # surfaced to the caller below
                q.put(ex)
            q.put(None)

        t0 = time.perf_counter()
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            while True:
                t = q.get()
                if t is None:
                    break
                if isinstance(t, Exception):
                    raise t
                if halt.is_set():
                    continue             # drain whatever the loop produced after we asked it to stop
                st.gen_tokens += 1
                made.append(t)
                if t in self.chat.stop_ids:
                    st.finish = "stop"
                    continue
                piece = dec.push(t)
                if not piece:
                    continue
                if stop:
                    held += piece
                    hit = min((held.find(x) for x in stop if x in held), default=-1)
                    if hit >= 0:
                        if hit:
                            yield held[:hit]
                        held = ""
                        st.finish = "stop"
                        halt.set()
                        continue
                    if len(held) > keep:
                        out, held = held[:len(held) - keep], held[len(held) - keep:]
                        yield out
                else:
                    yield piece
            if st.finish != "stop" or not stop:
                rest = held + dec.flush()
                if rest:
                    yield rest
        finally:
            halt.set()
            worker.join()
            st.decode_s = time.perf_counter() - t0
            self._remember(made)

    def _token_bytes(self):
        tb = getattr(self, "_tb", None)
        if tb is None:
            tb = self._tb = [b"" if self.tok.types[i] in (3, 4) else self.tok.token_bytes(i) for i in range(len(self.tok.tokens))]
        return tb

    def _string_stops(self):
        s = getattr(self, "_sstops", None)
        if s is None:
            tb = self._token_bytes()
            ids = [i for i, b in enumerate(tb) if not b or any(c < 32 or c in (34, 92) for c in b)]
            import ctypes
            s = self._sstops = (ctypes.c_int * len(ids))(*ids)      # built once: the list is long
        return s

    @staticmethod
    def _fit_string_token(grammar, data: bytes) -> bytes:
        """The part of a token that fits the grammar, with raw control characters JSON-escaped. An end-of-turn token
        inside a string closes the string."""
        if not data:
            return b'"'
        out = bytearray()
        for b in data:
            if grammar.accepts(bytes(out) + bytes([b])):
                out.append(b)
                continue
            esc = {10: b"\\n", 13: b"\\r", 9: b"\\t"}.get(b, b"\\u%04x" % b) if b < 32 else b""
            if esc and grammar.accepts(bytes(out) + esc):
                out += esc
            else:
                break
        return bytes(out)

    def stream_constrained(self, ids: list[int], grammar, max_tokens: int = 1024, sampling: Sampling | None = None,
                           stats: Stats | None = None):
        """JSON output held to a grammar (see grammar.py). Text the grammar forces (keys, punctuation) is not sampled:
        it is tokenized and run through the model in one batched pass. Everything else is sampled among the tokens
        the grammar allows. Yields text pieces. Caller must hold self.lock."""
        import random
        s = sampling or self.defaults
        st = stats if stats is not None else Stats()
        st.prompt_tokens = len(ids)
        room = self.engine.ctx - len(ids) - 1
        if room <= 0:
            raise ValueError(f"prompt has {len(ids)} tokens; context is {self.engine.ctx}")
        max_tokens = min(max_tokens, room)
        self._prepare(ids, st)
        e, tb = self.engine, self._token_bytes()
        rng = random.Random(s.seed or None)
        dec = StreamDecoder(self.tok)
        made: list[int] = []
        t0 = time.perf_counter()
        try:
            while st.gen_tokens < max_tokens and not grammar.finished():
                forced = grammar.forced()
                if forced:
                    toks = self.tok.encode(forced.decode("utf-8"), special=False, add_bos=False)[:max_tokens - st.gen_tokens]
                    done = b"".join(tb[t] for t in toks)
                    e.feed(toks)
                    grammar.advance(done)
                    st.forced_tokens += len(toks)
                elif grammar.in_string() and max_tokens - st.gen_tokens > 1:
                    # String content is free text: let the engine's own loop write it, with drafts, until a token that
                    # could end or break the string (quote, backslash, control character, end of turn).
                    got = e.generate(max_tokens - st.gen_tokens, temperature=s.temperature, top_k=s.top_k, top_p=s.top_p,
                                     min_p=s.min_p, seed=(rng.getrandbits(31) or 1) if s.temperature > 0 else 0,
                                     stop=self._string_stops())
                    toks = got[:-1]                           # already run through the model
                    for t in toks:
                        grammar.advance(tb[t])
                    last, fit = got[-1], self._fit_string_token(grammar, tb[got[-1]])
                    more = [last] if fit and fit == tb[last] else \
                        self.tok.encode(fit.decode("utf-8", "ignore"), special=False, add_bos=False)
                    if not more or not grammar.accepts(b"".join(tb[t] for t in more)):
                        more = self.tok.encode('"', special=False, add_bos=False)
                    e.feed(more)
                    grammar.advance(b"".join(tb[t] for t in more))
                    toks = toks + more
                else:
                    vals, idx = e.topk(64)
                    fb = grammar.first_bytes()
                    cand = [(v, i) for v, i in zip(vals, idx) if tb[i] and tb[i][0] in fb and grammar.accepts(tb[i])]
                    if not cand:
                        if grammar.complete():
                            break
                        lg = e.logits()                       # rare: nothing in the top 64 fits, look further down
                        import numpy as np
                        for i in np.argsort(-lg)[:50000]:
                            i = int(i)
                            if tb[i] and tb[i][0] in fb and grammar.accepts(tb[i]):
                                cand.append((float(lg[i]), i))
                                if len(cand) >= 4:
                                    break
                        if not cand:
                            break
                    if s.temperature <= 0 or len(cand) == 1:
                        tok = max(cand)[1]
                    else:
                        cand.sort(reverse=True)
                        cand = cand[:max(1, s.top_k)]
                        w = [pow(2.718281828459045, (v - cand[0][0]) / s.temperature) for v, _ in cand]
                        tot, acc, keep = sum(w), 0.0, 0
                        for x in w:                           # top-p cut
                            acc += x / tot
                            keep += 1
                            if acc >= s.top_p:
                                break
                        tok = rng.choices([i for _, i in cand[:keep]], weights=w[:keep])[0]
                    toks = [tok]
                    e.feed(toks)
                    grammar.advance(tb[tok])
                made.extend(toks)
                st.gen_tokens += len(toks)
                piece = "".join(dec.push(t) for t in toks)
                if piece:
                    yield piece
            rest = dec.flush()
            if rest:
                yield rest
            st.finish = "stop" if grammar.complete() else "length"
        finally:
            st.decode_s = time.perf_counter() - t0
            self._remember(made)

    def chat_stream(self, messages, enable_thinking=True, tools=None, grammar=None, **kw):
        if grammar is not None:        # structured output: the answer is the JSON value, so no reasoning block
            prompt = self.chat.render(messages, enable_thinking=False, tools=tools)
            kw.pop("stop", None)
            for piece in self.stream_constrained(self.tok.encode(prompt), grammar, **kw):
                yield "content", piece
            return
        prompt = self.chat.render(messages, enable_thinking=enable_thinking, tools=tools)
        ids = self.tok.encode(prompt)
        split = ReasoningSplitter(prompt, self.chat.think_tags)
        for piece in self.stream(ids, **kw):
            for kind, txt in split.push(piece):
                yield kind, txt
        for kind, txt in split.flush():
            yield kind, txt

    def close(self):
        self.engine.close()
