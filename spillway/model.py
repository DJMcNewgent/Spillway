"""GGUF inspection: architecture, MoE vs dense, per-tensor sizes, KV cache cost, MTP heads, SWA."""
from __future__ import annotations

import glob
import hashlib
import os
import re
from dataclasses import dataclass, field

MB = 1024 ** 2
GiB = 1024 ** 3

EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.")
DENSE_FFN_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)\.weight")
SHARED_RE = re.compile(r"^blk\.(\d+)\.ffn_\w+_shexp\.")
LAYER_RE = re.compile(r"^blk\.(\d+)\.")
KV_TENSOR_RE = re.compile(r"^blk\.(\d+)\.attn_(k|kv|kv_a_mqa|k_b)\.weight")
QKV_RE = re.compile(r"^blk\.(\d+)\.attn_qkv\.weight")
SSM_RE = re.compile(r"^blk\.(\d+)\.(ssm_|time_mix|shortconv)")
LAZY_THRESHOLD = 4 * GiB   # llama.cpp --lazy-mode auto reads tensors above this from disk on demand

# bytes per element of each KV cache type (block quant overhead included)
KV_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "f8_e4m3": 1.0, "q8_0": 34 / 32, "q5_1": 24 / 32,
            "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


@dataclass
class Tensor:
    name: str
    nbytes: int
    layer: int | None
    kind: str        # expert | ffn | shared | layer | embed | output | other

    @property
    def ttype(self) -> str:
        """gate | up | down | gate_up for expert/ffn tensors."""
        return self.name.split(".")[2].replace("ffn_", "").replace("_exps", "")


@dataclass
class ModelInfo:
    path: str
    files: list[str]
    arch: str
    name: str
    n_layer: int
    n_embd: int
    n_vocab: int
    n_ctx_train: int
    n_head: int
    n_head_kv: list[int]
    head_dim_k: int
    head_dim_v: int
    kv_lora_rank: int | None             # MLA models (DeepSeek style) store compressed KV
    n_expert: int
    n_expert_used: int
    n_expert_shared: int
    attn_layers: list[int]               # layers that own a KV cache (hybrid models skip some)
    swa_layers: set[int] = field(default_factory=set)
    swa_window: int = 0
    nextn_layers: int = 0                # built-in multi-token-prediction (MTP) heads
    tensors: list[Tensor] = field(default_factory=list)
    file_type: str = ""

    # ---------------------------------------------------------- derived
    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1 and any(t.kind == "expert" for t in self.tensors)

    @property
    def has_mtp(self) -> bool:
        return self.nextn_layers > 0

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def bytes_of(self, kind: str) -> int:
        return sum(t.nbytes for t in self.tensors if t.kind == kind)

    def layer_bytes(self, i: int, kinds=("layer", "shared", "expert", "ffn")) -> int:
        return sum(t.nbytes for t in self.tensors if t.layer == i and t.kind in kinds)

    @property
    def lazy_tensors(self) -> list[Tensor]:
        """Huge lookup tables (e.g. per-layer token embeddings) that llama.cpp can read on demand."""
        return [t for t in self.tensors if t.kind == "embed" and t.nbytes > LAZY_THRESHOLD]

    @property
    def spill_kind(self) -> str:
        """Tensors that can move to CPU while the rest of the layer stays on GPU."""
        return "expert" if self.is_moe else "ffn"

    @property
    def active_fraction(self) -> float:
        if not self.is_moe:
            return 1.0
        return self.n_expert_used / self.n_expert

    @property
    def active_bytes(self) -> int:
        """Weights touched for one decoded token (what memory bandwidth must move)."""
        return int(self.total_bytes - self.bytes_of("embed")
                   - self.bytes_of("expert") * (1 - self.active_fraction))

    def kv_bytes_per_token_layer(self, layer: int, kv_type: str = "f16") -> float:
        if layer not in self.attn_layers:
            return 0.0
        b = KV_BYTES.get(kv_type, 2.0)
        if self.kv_lora_rank:
            return (self.kv_lora_rank + 64) * b
        hk = self.n_head_kv[layer] if layer < len(self.n_head_kv) else self.n_head_kv[-1]
        return hk * (self.head_dim_k + self.head_dim_v) * b

    def kv_bytes(self, ctx: int, kv_type: str = "f16", layers=None, ubatch: int = 512) -> int:
        layers = range(self.n_layer) if layers is None else layers
        total = 0.0
        for i in layers:
            per_tok = self.kv_bytes_per_token_layer(i, kv_type)
            if not per_tok:
                continue
            n = min(ctx, self.swa_window + ubatch) if i in self.swa_layers else ctx
            total += n * per_tok
        return int(total)

    def summary(self) -> str:
        L = [f"Model: {self.name}  ({os.path.basename(self.path)}{', %d parts' % len(self.files) if len(self.files) > 1 else ''})",
             f"Arch: {self.arch}   layers: {self.n_layer}   embd: {self.n_embd}   vocab: {self.n_vocab}   "
             f"train ctx: {self.n_ctx_train}",
             f"Size: {self.total_bytes / GiB:.2f} GB   type: {self.file_type or 'mixed'}"]
        if self.is_moe:
            L.append(f"Type: MoE, {self.n_expert} experts, {self.n_expert_used} active per token"
                     + (f", {self.n_expert_shared} shared" if self.n_expert_shared else ""))
            L.append(f"   expert weights: {self.bytes_of('expert')/GiB:.2f} GB   "
                     f"shared experts: {self.bytes_of('shared')/GiB:.2f} GB   "
                     f"attention+other: {self.bytes_of('layer')/GiB:.2f} GB   "
                     f"embed/output: {(self.bytes_of('embed')+self.bytes_of('output'))/GiB:.2f} GB")
        else:
            L.append(f"Type: dense (every weight is used for every token)   FFN weights: "
                     f"{self.bytes_of('ffn')/GiB:.2f} GB   attention+other: {self.bytes_of('layer')/GiB:.2f} GB")
        if self.lazy_tensors:
            L.append(f"   {sum(t.nbytes for t in self.lazy_tensors)/GiB:.1f} GB lookup table read on demand "
                     f"(stays on disk/page cache, needs mmap)")
        L.append(f"Read per token: ~{self.active_bytes/GiB:.2f} GB")
        kv = self.kv_bytes(1024, "f16")
        notes = []
        if self.kv_lora_rank:
            notes.append("MLA compressed")
        if len(self.attn_layers) != self.n_layer:
            notes.append(f"{len(self.attn_layers)} of {self.n_layer} layers have KV, hybrid")
        if self.swa_layers:
            notes.append(f"{len(self.swa_layers)} sliding-window layers, window {self.swa_window}")
        L.append(f"KV cache (f16): {kv/MB:.0f} MB per 1k tokens" + (f" ({'; '.join(notes)})" if notes else ""))
        if self.has_mtp:
            L.append(f"MTP: {self.nextn_layers} built-in draft head(s), speculative decoding available")
        return "\n".join(L)


def _split_parts(path: str) -> list[str]:
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    parts = sorted(glob.glob(f"{glob.escape(m.group(1))}-*-of-{m.group(3)}.gguf"))
    return parts or [path]


def _field(reader, key, default=None):
    f = reader.fields.get(key)
    if f is None:
        return default
    try:
        if hasattr(f, "contents"):                 # gguf >= 0.11
            return f.contents()
        from gguf import GGUFValueType as T

        def one(idx, typ):
            v = f.parts[idx]
            return bytes(v).decode("utf-8", "replace") if typ == T.STRING else v.tolist()[0]
        if f.types[0] == T.ARRAY:
            return [one(i, f.types[-1]) for i in f.data]
        return one(f.data[0], f.types[0])
    except Exception:
        return default


def classify(name: str) -> tuple[int | None, str]:
    m = EXPERT_RE.match(name)
    if m:
        return int(m.group(1)), "expert"
    m = SHARED_RE.match(name)
    if m:
        return int(m.group(1)), "shared"
    m = DENSE_FFN_RE.match(name)
    if m:
        return int(m.group(1)), "ffn"
    m = LAYER_RE.match(name)
    if m:
        return int(m.group(1)), "layer"
    if name.startswith("token_embd") or name.startswith("per_layer_token_embd"):
        return None, "embed"
    if name.startswith("output") or name.startswith("rope"):
        return None, "output"
    return None, "other"


FILE_TYPES = {0: "F32", 1: "F16", 7: "Q8_0", 2: "Q4_0", 3: "Q4_1", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
              11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
              17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
              23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
              29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4"}


def inspect_reference(path: str) -> ModelInfo:
    """The original reader built on the gguf package. Slow; kept only so tests can compare."""
    from gguf import GGUFReader

    files = _split_parts(path)
    first = GGUFReader(files[0], "r")
    arch = _field(first, "general.architecture", "llama")

    def a(k, d=None):
        return _field(first, f"{arch}.{k}", d)

    tensors: list[Tensor] = []
    embd_shape = None
    for fp in files:
        r = first if fp == files[0] else GGUFReader(fp, "r")
        for t in r.tensors:
            layer, kind = classify(t.name)
            if t.name == "token_embd.weight":
                embd_shape = [int(x) for x in t.shape]
            tensors.append(Tensor(t.name, int(t.n_bytes), layer, kind))

    n_layer = int(a("block_count", 0) or 0) or (1 + max((t.layer for t in tensors if t.layer is not None), default=-1))
    n_embd = int(a("embedding_length", 0) or 0)
    n_head = a("attention.head_count", 1)
    n_head = max(n_head) if isinstance(n_head, list) else int(n_head or 1)
    hkv = a("attention.head_count_kv", n_head)
    hkv = [int(x) for x in hkv] if isinstance(hkv, list) else [int(hkv)] * n_layer
    hd_k = int(a("attention.key_length", 0) or 0) or (n_embd // max(n_head, 1))
    hd_v = int(a("attention.value_length", 0) or 0) or hd_k
    n_vocab = int(a("vocab_size", 0) or 0)
    if not n_vocab:
        toks = first.fields.get("tokenizer.ggml.tokens")
        n_vocab = (len(toks.data) if toks is not None else 0) or (max(embd_shape) if embd_shape else 32000)

    # Which layers keep a KV cache: explicit K tensors, or fused QKV in layers without recurrent/SSM state.
    ssm_layers = {int(m.group(1)) for t in tensors if (m := SSM_RE.match(t.name))}
    kv_layers = {int(m.group(1)) for t in tensors if (m := KV_TENSOR_RE.match(t.name))}
    kv_layers |= {int(m.group(1)) for t in tensors if (m := QKV_RE.match(t.name))} - ssm_layers
    kv_layers = sorted(i for i in kv_layers if i >= len(hkv) or hkv[i] > 0) or list(range(n_layer))

    # Sliding-window attention: those layers only cache the last `window` tokens.
    window = int(a("attention.sliding_window", 0) or 0)
    swa: set[int] = set()
    if window:
        pat = a("attention.sliding_window_pattern")
        if isinstance(pat, list):
            swa = {i for i, is_swa in enumerate(pat) if is_swa}
        elif isinstance(pat, int) and pat > 1:
            swa = {i for i in range(n_layer) if (i + 1) % pat != 0}
        else:
            swa = {i for i in range(n_layer) if i % 2 == 0}      # common alternating layout
        swa &= set(kv_layers)

    ft = _field(first, "general.file_type")
    return ModelInfo(
        path=path, files=files, arch=arch,
        name=_field(first, "general.name", os.path.basename(path)) or os.path.basename(path),
        n_layer=n_layer, n_embd=n_embd, n_vocab=n_vocab,
        n_ctx_train=int(a("context_length", 4096) or 4096),
        n_head=n_head, n_head_kv=hkv, head_dim_k=hd_k, head_dim_v=hd_v,
        kv_lora_rank=(int(a("attention.kv_lora_rank")) if a("attention.kv_lora_rank") else None),
        n_expert=int(a("expert_count", 0) or 0),
        n_expert_used=int(a("expert_used_count", 0) or 0),
        n_expert_shared=int(a("expert_shared_count", 0) or 0),
        attn_layers=kv_layers, swa_layers=swa, swa_window=window,
        nextn_layers=int(a("nextn_predict_layers", 0) or 0)
        or (1 if any(".nextn." in t.name for t in tensors) else 0),
        tensors=tensors,
        file_type=FILE_TYPES.get(int(ft), str(ft)) if isinstance(ft, int) else "",
    )


_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_header_kv(path: str) -> dict:
    """Read GGUF metadata, growing the read size if the header is larger than the first chunk."""
    return read_header(path, tensors=False)[0]


def read_header(path: str, tensors: bool = True) -> tuple[dict, list, int]:
    """(metadata, [(name, dims, type id, offset)], data start) of one GGUF file."""
    import struct
    last = None
    for size in (8, 64, 512):
        try:
            return _read_header_kv(path, size * 1024 * 1024, tensors)
        except (struct.error, IndexError) as e:
            last = e
    raise ValueError(f"{os.path.basename(path)} cannot be read: its header is damaged or the download is "
                     f"incomplete ({last}).")


def _read_header_kv(path: str, max_bytes: int, tensors: bool = False) -> tuple[dict, list, int]:
    """Fast GGUF header reader (no numpy). String arrays are not decoded: the tokenizer vocabulary is
    returned as a fingerprint {'count', 'hash'} instead."""
    import struct
    with open(path, "rb") as f:
        buf = f.read(max_bytes)
    if buf[:4] != b"GGUF":
        raise ValueError(f"{os.path.basename(path)} is not a GGUF model file.")
    mv = memoryview(buf)
    version = struct.unpack_from("<I", buf, 4)[0]
    off = 8
    if version == 1:
        raise ValueError(f"{os.path.basename(path)} is a GGUF version 1 file, a format from 2023 that current "
                         f"llama.cpp can no longer load. Download or convert the model again.")
    else:
        n_t, n_kv = struct.unpack_from("<QQ", buf, off)
        off += 16

    def rstr(o):
        n = struct.unpack_from("<Q", buf, o)[0]
        if o + 8 + n > len(buf):
            raise struct.error("string runs past the bytes read so far")
        return bytes(mv[o + 8:o + 8 + n]), o + 8 + n

    def rval(t, o):
        if t == 8:
            s_, o = rstr(o)
            return s_.decode("utf-8", "replace"), o
        if t == 9:
            et, cnt = struct.unpack_from("<IQ", buf, o)
            o += 12
            if et == 8:
                h = hashlib.sha1()
                step = max(1, cnt // 512)
                for i in range(cnt):
                    n = struct.unpack_from("<Q", buf, o)[0]
                    if i % step == 0:
                        h.update(mv[o + 8:o + 8 + n])
                    o += 8 + n
                return {"count": cnt, "hash": h.hexdigest()[:16]}, o
            fmt = _GGUF_SCALARS[et]
            size = struct.calcsize(fmt)
            if cnt <= 4096:
                vals = [struct.unpack_from(fmt, buf, o + i * size)[0] for i in range(cnt)]
            else:
                vals = {"count": cnt}
            return vals, o + cnt * size
        fmt = _GGUF_SCALARS[t]
        return struct.unpack_from(fmt, buf, o)[0], o + struct.calcsize(fmt)

    kv = {}
    for _ in range(n_kv):
        k, off = rstr(off)
        t = struct.unpack_from("<I", buf, off)[0]
        off += 4
        kv[k.decode("utf-8", "replace")], off = rval(t, off)
    tens = []
    if tensors:
        for _ in range(n_t):
            name, off = rstr(off)
            nd = struct.unpack_from("<I", buf, off)[0]
            dims = struct.unpack_from(f"<{nd}Q", buf, off + 4)
            ty, toff = struct.unpack_from("<IQ", buf, off + 4 + 8 * nd)
            off += 16 + 8 * nd
            tens.append((name.decode("utf-8", "replace"), dims, ty, toff))
    align = kv.get("general.alignment", 32) or 32
    return kv, tens, (off + align - 1) // align * align


def inspect(path: str) -> ModelInfo:
    """Model structure from the GGUF header alone. Tensor sizes come from the offsets in the file, so new
    quantization types need no table here (sizes include up to 31 bytes of alignment padding each)."""
    files = _split_parts(path)
    kv: dict = {}
    tensors: list[Tensor] = []
    embd_shape = None
    for fp in files:
        k, tens, data_start = read_header(fp)
        kv = kv or k
        order = sorted(tens, key=lambda t: t[3])
        ends = [t[3] for t in order[1:]] + [os.path.getsize(fp) - data_start]
        size = {t[0]: end - t[3] for t, end in zip(order, ends)}
        for name, dims, _ty, _off in tens:
            layer, kind = classify(name)
            if name == "token_embd.weight":
                embd_shape = [int(x) for x in dims]
            tensors.append(Tensor(name, int(size[name]), layer, kind))
    arch = kv.get("general.architecture", "llama")

    def a(k, d=None):
        v = kv.get(f"{arch}.{k}", d)
        return d if isinstance(v, dict) else v          # arrays too long to be worth decoding

    def num(k, d=0) -> int:
        """A count that some architectures give per layer (Nemotron: [0, 9, 0, 9, ...]): take the largest."""
        v = a(k, d)
        if isinstance(v, list):
            v = max([x for x in v if isinstance(x, (int, float))] or [d])
        return int(v or 0)

    n_layer = int(a("block_count", 0) or 0) or (1 + max((t.layer for t in tensors if t.layer is not None), default=-1))
    n_embd = int(a("embedding_length", 0) or 0)
    n_head = a("attention.head_count", 1)
    n_head = max(n_head) if isinstance(n_head, list) else int(n_head or 1)
    hkv = a("attention.head_count_kv", n_head)
    hkv = [int(x) for x in hkv] if isinstance(hkv, list) else [int(hkv)] * n_layer
    hd_k = int(a("attention.key_length", 0) or 0) or (n_embd // max(n_head, 1))
    hd_v = int(a("attention.value_length", 0) or 0) or hd_k
    n_vocab = int(a("vocab_size", 0) or 0)
    if not n_vocab:
        toks = kv.get("tokenizer.ggml.tokens")
        n_vocab = (toks.get("count", 0) if isinstance(toks, dict) else 0) or (max(embd_shape) if embd_shape else 32000)

    ssm_layers = {int(m.group(1)) for t in tensors if (m := SSM_RE.match(t.name))}
    kv_layers = {int(m.group(1)) for t in tensors if (m := KV_TENSOR_RE.match(t.name))}
    kv_layers |= {int(m.group(1)) for t in tensors if (m := QKV_RE.match(t.name))} - ssm_layers
    kv_layers = sorted(i for i in kv_layers if i >= len(hkv) or hkv[i] > 0) or list(range(n_layer))

    window = int(a("attention.sliding_window", 0) or 0)
    swa: set[int] = set()
    if window:
        pat = a("attention.sliding_window_pattern")
        if isinstance(pat, list):
            swa = {i for i, is_swa in enumerate(pat) if is_swa}
        elif isinstance(pat, int) and not isinstance(pat, bool) and pat > 1:
            swa = {i for i in range(n_layer) if (i + 1) % pat != 0}
        else:
            swa = {i for i in range(n_layer) if i % 2 == 0}
        swa &= set(kv_layers)

    ft = kv.get("general.file_type")
    return ModelInfo(
        path=path, files=files, arch=arch,
        name=kv.get("general.name") or os.path.basename(path),
        n_layer=n_layer, n_embd=n_embd, n_vocab=n_vocab,
        n_ctx_train=int(a("context_length", 4096) or 4096),
        n_head=n_head, n_head_kv=hkv, head_dim_k=hd_k, head_dim_v=hd_v,
        kv_lora_rank=(int(a("attention.kv_lora_rank")) if a("attention.kv_lora_rank") else None),
        n_expert=num("expert_count"),
        n_expert_used=num("expert_used_count"),
        n_expert_shared=num("expert_shared_count"),
        attn_layers=kv_layers, swa_layers=swa, swa_window=window,
        nextn_layers=num("nextn_predict_layers")
        or (1 if any(".nextn." in t.name for t in tensors) else 0),
        tensors=tensors,
        file_type=FILE_TYPES.get(int(ft), str(ft)) if isinstance(ft, int) else "",
    )


def quick_meta(path: str) -> dict | None:
    """Cheap metadata read used when scanning many files for draft models."""
    try:
        kv = read_header_kv(path)
    except Exception:
        return None
    arch = kv.get("general.architecture", "")
    toks = kv.get("tokenizer.ggml.tokens")
    n_vocab = toks["count"] if isinstance(toks, dict) else 0
    h = hashlib.sha1()
    for part in (kv.get("tokenizer.ggml.model", ""), n_vocab, kv.get("tokenizer.ggml.bos_token_id", ""),
                 kv.get("tokenizer.ggml.eos_token_id", ""), toks.get("hash", "") if isinstance(toks, dict) else ""):
        h.update(str(part).encode())
    return {
        "arch": arch,
        "name": kv.get("general.name", os.path.basename(path)),
        "n_vocab": n_vocab,
        "tok_hash": h.hexdigest()[:16] if n_vocab else "",
        "nextn": int(kv.get(f"{arch}.nextn_predict_layers", 0) or 0),
        "block_count": int(kv.get(f"{arch}.block_count", 0) or 0),
        "experts": int(kv.get(f"{arch}.expert_count", 0) or 0),
        "is_mmproj": arch == "clip" or "mmproj" in os.path.basename(path).lower(),
        "n_embd": int(kv.get(f"{arch}.embedding_length", 0) or 0),
        # separate draft heads ("<arch>-assistant") say which model width they write into
        "n_embd_out": int(kv.get(f"{arch}.embedding_length_out", 0) or 0),
        # DFlash block-diffusion drafters: which target layers they read and how many tokens per block
        "dflash_block": int(kv.get("dflash.block_size", 0) or 0) if arch == "dflash" else 0,
        "dflash_max_layer": max(kv.get("dflash.target_layers") or [0]) if arch == "dflash" else 0,
        # NVIDIA LiLiCorr: a DFlash drafter with an extra scoring head; runs under --spec-type draft-dflash
        "lilicorr": any(k.startswith("lilicorr.") for k in kv),
        # second generation DFlash files carry the convolution keys; llama.cpp refuses the wrong --spec-type
        "dflash_v2": arch == "dflash" and "dflash.conv_kernel_size" in kv,
    }
