"""ctypes binding for the native engine (engine/spillway_engine.dll or libspillway_engine.so)."""
from __future__ import annotations

import ctypes as C
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TOKEN_CB = C.CFUNCTYPE(C.c_int, C.c_int, C.c_void_p)


def _lib_path(kind: str = "q36") -> Path:
    base = {"q4": "spillway_q4", "g4": "spillway_g4", "nemo": "spillway_nemo"}.get(kind, "spillway_engine")
    name = base + ".dll" if sys.platform == "win32" else "lib" + base + ".so"
    for p in (ROOT / "engine" / name, Path(__file__).resolve().parent / name):
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found; run engine/build.bat first")


_libs = {}


def lib(kind: str = "q36"):
    _lib = _libs.get(kind)
    if _lib is None:
        if kind in ("g4", "nemo") and sys.platform == "win32":
            # the Gemma 4 library needs cuBLAS; Python does not search PATH for a library's own dependencies
            dirs = {os.path.join(os.environ.get("CUDA_PATH", ""), "bin")} | {d for d in os.environ.get("PATH", "").split(os.pathsep) if "cuda" in d.lower()}
            for d in dirs:
                if d and os.path.isdir(d):
                    try:
                        os.add_dll_directory(d)
                    except OSError:
                        pass
        L = C.CDLL(str(_lib_path(kind)))
        L.spw_last_error.restype = C.c_char_p
        L.spw_open.restype = C.c_void_p
        L.spw_open.argtypes = [C.c_char_p, C.c_int, C.c_int]
        L.spw_info.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        L.spw_reset.argtypes = [C.c_void_p]
        L.spw_pos.argtypes = [C.c_void_p]
        L.spw_feed.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.c_int, C.c_int]
        L.spw_topk.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.POINTER(C.c_int), C.c_int]
        L.spw_logits.argtypes = [C.c_void_p, C.POINTER(C.c_float)]
        L.spw_generate.argtypes = [C.c_void_p, C.c_int, C.c_float, C.c_int, C.c_float, C.c_float, C.c_ulonglong,
                                   C.POINTER(C.c_int), C.c_int, C.POINTER(C.c_int), TOKEN_CB, C.c_void_p]
        L.spw_checkpoint.argtypes = [C.c_void_p, C.c_int]
        L.spw_restore.argtypes = [C.c_void_p, C.c_int]
        L.spw_set_batch.argtypes = [C.c_void_p, C.c_int]
        L.spw_close.argtypes = [C.c_void_p]
        L.spw_set_spec.argtypes = [C.c_void_p, C.c_int, C.c_int]
        L.spw_set_spec.restype = None
        L.spw_spec_stats.argtypes = [C.c_void_p, C.POINTER(C.c_longlong)]
        L.spw_spec_stats.restype = None
        L.spw_has_mtp.argtypes = [C.c_void_p]
        L.spw_store_add.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.c_int]
        L.spw_store_clear.argtypes = [C.c_void_p]
        L.spw_store_clear.restype = None
        L.spw_store_stats.argtypes = [C.c_void_p, C.POINTER(C.c_longlong), C.c_int]
        L.spw_store_stats.restype = None
        _lib = _libs[kind] = L
    return _lib


class EngineError(RuntimeError):
    pass


class Engine:
    """One loaded model on one GPU. Not thread safe: callers serialize access."""

    def __init__(self, model_path: str, ctx: int = 0, device: int = -1):
        self.kind = "q36"
        target = str(model_path)
        try:
            from . import gguf_meta
            arch = gguf_meta.read(str(model_path), tensors=False).get("general.architecture")
            if arch == "qwen4exp":
                self.kind = "q4"
                target = str(self._q4_manifest(model_path))
            elif arch == "gemma4":
                self.kind = "g4"
                target = str(self._g4_manifest(model_path))
                self._g4_draft(model_path)
            elif arch == "nemotron_h_moe":
                self.kind = "nemo"
                target = str(self._g4_manifest(model_path))
                self._nemo_draft(model_path)
        except OSError:
            pass
        L = self.L = lib(self.kind)
        self.h = L.spw_open(target.encode(), int(ctx), int(device))
        if not self.h:
            raise EngineError(L.spw_last_error().decode(errors="replace"))
        buf = C.create_string_buffer(1024)
        L.spw_info(self.h, buf, 1024)
        self.info = json.loads(buf.value.decode())
        self.ctx = self.info["ctx"]
        self.n_vocab = self.info["n_vocab"]
        self.tokens: list[int] = []      # every token that has been run through the model, in order

    @staticmethod
    def _q4_manifest(model_path) -> Path:
        """Tensor manifest for the qwen4exp engine (type, shape, shard and offset of every tensor); written once."""
        import os
        import subprocess
        out = Path(os.environ.get("SPILLWAY_CACHE") or ROOT / "cache") / "q4_manifest.txt"
        if not out.exists() or out.stat().st_mtime < Path(model_path).stat().st_mtime:
            subprocess.run([sys.executable, str(ROOT / "tools" / "q4_manifest.py"), str(Path(model_path).parent), str(out)], check=True)
        return out

    @staticmethod
    def _g4_manifest(model_path) -> Path:
        """Tensor manifest for the gemma4 engine; one per model file, rewritten when the file is newer."""
        import subprocess
        mp = Path(model_path)
        out = Path(os.environ.get("SPILLWAY_CACHE") or ROOT / "cache") / f"g4_{mp.stem}.{mp.stat().st_size}.manifest.txt"
        if not out.exists() or out.stat().st_mtime < mp.stat().st_mtime:
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(ROOT / "tools" / "g4_manifest.py"), str(mp), str(out)], check=True, stdout=subprocess.DEVNULL)
        return out

    @classmethod
    def _g4_draft(cls, model_path):
        """Point the engine at the model's assistant draft head, if one is on this machine (env SPW_G4_DRAFT: "0" for
        none, a GGUF path to choose one). The engine reads the head's manifest path from the same variable."""
        want = os.environ.get("SPW_G4_DRAFT", "")
        if want.endswith(".manifest.txt"):
            return
        head = None
        if want and want != "0":
            head = want
        elif want != "0":
            try:
                if str(ROOT) not in sys.path:
                    sys.path.insert(0, str(ROOT))
                from spillway import model as M, spec
                heads = [h for h in spec.find_candidates(M.inspect(str(model_path))).get("mtp_heads", []) if h.get("assistant")]
                head = heads[0]["path"] if heads else None
            except Exception:
                head = None
        os.environ["SPW_G4_DRAFT"] = str(cls._g4_manifest(head)) if head else ""

    @classmethod
    def _nemo_draft(cls, model_path):
        """Point the Nemotron engine at the drafter file beside the model (NAME-LiLiCorr.gguf), if there is one.
        Env SPW_NEMO_DRAFT: "0" for none, a GGUF path to choose one."""
        want = os.environ.get("SPW_NEMO_DRAFT", "")
        if want.endswith(".manifest.txt"):
            return
        head = None
        if want and want != "0":
            head = want
        elif want != "0":
            mp = Path(model_path)
            cands = sorted(mp.parent.glob(mp.stem + "-LiLiCorr*.gguf"))
            head = str(cands[0]) if cands else None
        os.environ["SPW_NEMO_DRAFT"] = str(cls._g4_manifest(head)) if head else ""

    def _check(self, rc: int):
        if rc < 0:
            raise EngineError(self.L.spw_last_error().decode(errors="replace"))
        return rc

    def reset(self):
        self._check(self.L.spw_reset(self.h))
        self.tokens = []

    def feed(self, ids: list[int], logits: bool = True):
        if not ids:
            return
        arr = (C.c_int * len(ids))(*ids)
        self._check(self.L.spw_feed(self.h, arr, len(ids), 1 if logits else 0))
        self.tokens.extend(ids)

    def topk(self, k: int = 64):
        v = (C.c_float * k)()
        i = (C.c_int * k)()
        n = self._check(self.L.spw_topk(self.h, v, i, k))
        return list(v[:n]), list(i[:n])

    def logits(self):
        import numpy as np
        out = np.empty(self.n_vocab, dtype=np.float32)
        self._check(self.L.spw_logits(self.h, out.ctypes.data_as(C.POINTER(C.c_float))))
        return out

    def generate(self, n_max: int, temperature: float = 0.0, top_k: int = 20, top_p: float = 0.95, min_p: float = 0.0,
                 seed: int = 0, stop: list[int] | None = None, on_token=None) -> list[int]:
        """Sample up to n_max tokens after a feed(..., logits=True). Every returned token except the last has been
        run through the model; the last one is pending (feed it to continue)."""
        stop = stop or []
        st = stop if isinstance(stop, C.Array) else (C.c_int * max(1, len(stop)))(*stop)   # a prebuilt array is reused as is
        out = (C.c_int * max(1, n_max))()
        if on_token is None:
            cb = TOKEN_CB(0)
        else:
            def _cb(t, _u):
                try:
                    return 1 if on_token(t) else 0
                except Exception:
                    return 1
            cb = TOKEN_CB(_cb)
        n = self._check(self.L.spw_generate(self.h, n_max, temperature, top_k, top_p, min_p, seed or 0, st, len(stop), out,
                                           cb, None))
        toks = list(out[:n])
        self.tokens.extend(toks[:-1])
        return toks

    def set_batch(self, on: bool):
        """Batched prefill on (default) or off (every prompt token through the per-token decode path)."""
        self.L.spw_set_batch(self.h, 1 if on else 0)

    def set_spec(self, on: bool, min_match: int = 0):
        """Burst decode with copy drafts: when the model starts repeating text that is already in the context, the
        continuation is proposed from there and verified many tokens at a time. Output is unchanged."""
        mode = on if isinstance(on, int) and not isinstance(on, bool) else (3 if on else 0)   # 1 copy, 2 MTP, 3 both
        self.L.spw_set_spec(self.h, int(mode), int(min_match))

    def spec_stats(self) -> dict:
        v = (C.c_longlong * 8)()
        self.L.spw_spec_stats(self.h, v)
        return {"bursts": v[0], "drafted": v[1], "accepted": v[2], "plain_steps": v[3],
                "mtp_bursts": v[4], "mtp_drafted": v[5], "mtp_accepted": v[6], "mtp_wasted": v[7]}

    def store_add(self, ids) -> int:
        """Draft store: token runs of earlier outputs (negative ids separate runs). Copy drafts can come from here
        when the current context has nothing to copy. Returns the store size in tokens."""
        n = len(ids)
        if not n:
            return 0
        return self.L.spw_store_add(self.h, (C.c_int * n)(*ids), n)

    def store_clear(self):
        self.L.spw_store_clear(self.h)

    def store_stats(self, min_match: int = 0) -> dict:
        v = (C.c_longlong * 4)()
        self.L.spw_store_stats(self.h, v, int(min_match))
        return {"bursts": v[0], "drafted": v[1], "accepted": v[2], "tokens": v[3]}

    @property
    def has_mtp(self) -> bool:
        """True when the file's MTP draft block is loaded (SPW_MTP=1 and a file with nextn_predict_layers)."""
        return bool(self.L.spw_has_mtp(self.h))

    def checkpoint(self, slot: int) -> list[int]:
        """Save the state after the tokens fed so far; returns the token list it corresponds to."""
        self._check(self.L.spw_checkpoint(self.h, slot))
        return list(self.tokens)

    def restore(self, slot: int, tokens: list[int]):
        self._check(self.L.spw_restore(self.h, slot))
        self.tokens = list(tokens)

    @property
    def pos(self) -> int:
        return self.L.spw_pos(self.h)

    def close(self):
        if self.h:
            self.L.spw_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
