"""Byte-level BPE tokenizer built from a GGUF's tokenizer.ggml.* arrays (gpt2 model type, Qwen pre-tokenizer)."""
from __future__ import annotations

import regex

# pre-tokenizer patterns by tokenizer.ggml.pre (same expressions llama.cpp uses)
PRE = {
    "pixtral": r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])*(?:(?=[\p{L}\p{M}])[^A-Z])+|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])+(?:(?=[\p{L}\p{M}])[^A-Z])*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen35": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen2": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "llama-bpe": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}
PRE["tekken"] = PRE["pixtral"]
CONTROL, USER_DEFINED = 3, 4


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Tokenizer:
    def __init__(self, meta):
        model = meta.get("tokenizer.ggml.model", "")
        if model != "gpt2":
            raise ValueError(f"tokenizer model {model!r} not supported yet (byte-level BPE only)")
        self.tokens: list[str] = meta["tokenizer.ggml.tokens"]
        self.types = list(meta.get("tokenizer.ggml.token_type", [1] * len(self.tokens)))
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        merges = meta.get("tokenizer.ggml.merges", [])
        self.ranks = {tuple(mg.split(" ", 1)): i for i, mg in enumerate(merges)}
        pre = meta.get("tokenizer.ggml.pre", "qwen35")
        self.pat = regex.compile(PRE.get(pre, PRE["qwen35"]))
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.special = {t: i for i, t in enumerate(self.tokens) if self.types[i] in (CONTROL, USER_DEFINED)}
        self._special_re = regex.compile("|".join(regex.escape(t) for t in sorted(self.special, key=len, reverse=True))) \
            if self.special else None
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", False))
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------ encode
    def _bpe(self, word: str) -> list[int]:
        if word in self.vocab:
            return [self.vocab[word]]
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        parts = list(word)
        while len(parts) > 1:
            best, bi = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
        out = []
        for p in parts:
            i = self.vocab.get(p)
            if i is None:   # should not happen for byte-level BPE; fall back to single bytes
                out.extend(self.vocab[c] for c in p if c in self.vocab)
            else:
                out.append(i)
        if len(self._cache) < 200000:
            self._cache[word] = out
        return out

    def _encode_plain(self, text: str) -> list[int]:
        ids = []
        for piece in self.pat.findall(text):
            ids.extend(self._bpe("".join(self.b2u[b] for b in piece.encode("utf-8"))))
        return ids

    def encode(self, text: str, special: bool = True, add_bos: bool | None = None) -> list[int]:
        ids: list[int] = []
        if (self.add_bos if add_bos is None else add_bos) and self.bos is not None:
            ids.append(int(self.bos))
        if special and self._special_re is not None:
            last = 0
            for m in self._special_re.finditer(text):
                if m.start() > last:
                    ids.extend(self._encode_plain(text[last:m.start()]))
                ids.append(self.special[m.group()])
                last = m.end()
            if last < len(text):
                ids.extend(self._encode_plain(text[last:]))
        else:
            ids.extend(self._encode_plain(text))
        return ids

    # ------------------------------------------------------------ decode
    def token_bytes(self, i: int) -> bytes:
        t = self.tokens[i]
        if self.types[i] in (CONTROL, USER_DEFINED):
            return t.encode("utf-8")
        try:
            return bytes(self.u2b[c] for c in t)
        except KeyError:
            return t.encode("utf-8")

    def decode(self, ids) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def id_of(self, text: str):
        return self.vocab.get(text)


class GemmaTokenizer:
    """tokenizer.ggml.model == "gemma4": spaces become U+2581, the text is cut at newlines only, merges run over whole
    lines of raw UTF-8 characters, and characters outside the vocabulary are written as <0xXX> byte tokens."""
    BYTE = 6
    SP = "\u2581"

    def __init__(self, meta):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.types = list(meta.get("tokenizer.ggml.token_type", [1] * len(self.tokens)))
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {}
        for i, mg in enumerate(meta.get("tokenizer.ggml.merges", [])):
            l, _, r = mg.partition(" ")
            self.ranks[(l, r)] = i
        self.special = {t: i for i, t in enumerate(self.tokens) if self.types[i] in (CONTROL, USER_DEFINED) and t}
        user = {t: i for t, i in self.special.items() if self.types[i] == USER_DEFINED}
        mk = lambda d: regex.compile("|".join(regex.escape(t) for t in sorted(d, key=len, reverse=True))) if d else None
        self._special_re, self._user_re = mk(self.special), mk(user)
        self._special_user = user
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.add_bos = True                                     # llama.cpp forces this on for Gemma 4
        self._lines = regex.compile("[^\n]+|\n+")
        self._bytes = [self.vocab.get(f"<0x{b:02X}>") for b in range(256)]

    def _bpe(self, word: str) -> list[int]:
        import heapq
        syms = list(word)
        n = len(syms)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap = []
        for i in range(n - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None:
                heap.append((r, i, syms[i], syms[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, l, rt = heapq.heappop(heap)
            j = nxt[i]
            if syms[i] != l or j < 0 or syms[j] != rt:             # one of the two was merged away since this was queued
                continue
            syms[i] = l + rt
            syms[j] = None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                q = ranks.get((syms[i], syms[k]))
                if q is not None:
                    heapq.heappush(heap, (q, i, syms[i], syms[k]))
            h = prv[i]
            if h >= 0:
                q = ranks.get((syms[h], syms[i]))
                if q is not None:
                    heapq.heappush(heap, (q, h, syms[h], syms[i]))
        out = []
        i = 0
        while i >= 0:
            t = syms[i]
            tid = self.vocab.get(t)
            if tid is None:
                out.extend(b for b in (self._bytes[c] for c in t.encode("utf-8")) if b is not None)
            else:
                out.append(tid)
            i = nxt[i]
        return out

    def _encode_plain(self, text: str) -> list[int]:
        ids = []
        for word in self._lines.findall(text.replace(" ", self.SP)):
            if word[0] == "\n" and word in self.vocab:
                ids.append(self.vocab[word])
            else:
                ids.extend(self._bpe(word))
        return ids

    def encode(self, text: str, special: bool = True, add_bos: bool | None = None) -> list[int]:
        ids: list[int] = []
        # a chat template that already writes the start token must not get a second one
        want_bos = (not (special and text.startswith(self.tokens[int(self.bos)]))) if add_bos is None and self.bos is not None else add_bos
        if want_bos and self.bos is not None:
            ids.append(int(self.bos))
        rx, table = (self._special_re, self.special) if special else (self._user_re, self._special_user)
        if rx is None:
            return ids + self._encode_plain(text)
        last = 0
        for m in rx.finditer(text):
            if m.start() > last:
                ids.extend(self._encode_plain(text[last:m.start()]))
            ids.append(table[m.group()])
            last = m.end()
        if last < len(text):
            ids.extend(self._encode_plain(text[last:]))
        return ids

    def token_bytes(self, i: int) -> bytes:
        t, ty = self.tokens[i], self.types[i]
        if ty == self.BYTE and len(t) == 6 and t.startswith("<0x"):
            return bytes([int(t[3:5], 16)])
        if ty in (CONTROL, USER_DEFINED):
            return t.encode("utf-8")
        return t.replace(self.SP, " ").encode("utf-8")

    def decode(self, ids) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def id_of(self, text: str):
        return self.vocab.get(text)


_BpeTokenizer = Tokenizer


def Tokenizer(meta):                                            # noqa: N802  (keeps the name every caller imports)
    return GemmaTokenizer(meta) if meta.get("tokenizer.ggml.model") == "gemma4" else _BpeTokenizer(meta)


class StreamDecoder:
    """Turns a stream of token ids into text, holding back incomplete UTF-8 sequences."""

    def __init__(self, tok):
        self.tok = tok
        self.buf = b""

    def push(self, i: int) -> str:
        self.buf += self.tok.token_bytes(i)
        for cut in range(len(self.buf), max(-1, len(self.buf) - 4), -1):
            try:
                s = self.buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[cut:]
            return s
        return self.flush() if len(self.buf) >= 8 else ""

    def flush(self) -> str:
        s = self.buf.decode("utf-8", errors="replace")
        self.buf = b""
        return s
