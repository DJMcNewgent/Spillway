"""Slow numpy reference of the qwen4exp forward pass (Qwen3.8 Flash Next), one token at a time, dense attention.
Purpose: pin the spec against llama.cpp before any CUDA is written, and count which experts get used.
Transcribed from llama.cpp src/models/qwen4exp.cpp (b12418). See the project doc milestone-10.

usage: q4_ref.py [--dir D] [--prompt TEXT | --ids 1,2,3] [--n 16] [--stats out.npy] [--top 5]"""
import argparse
import collections
import glob
import sys
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, quants

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DIR = (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M")
E, HC, NL = 2560, 4, 48
EPS = 1e-6
PLE_LAYER, PLE_EOS = 1, 248044
PLE_MULT = [23703573157769, 20109073645365, 8052911324071]
M64 = (1 << 64) - 1


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def silu(x): return x * sigmoid(x)
def rms(x): return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


class Ref:
    def __init__(self, d=DIR, expert_cache=1500):
        self.t = {}
        self.kv = {}
        for path in sorted(glob.glob(d + r"\*.gguf")):
            r = GGUFReader(path)
            self._r = getattr(self, "_r", []) + [r]
            for t in r.tensors:
                self.t[t.name] = t
            for k, f in r.fields.items():
                if k.startswith("qwen4exp.") and k not in self.kv:
                    try:
                        self.kv[k] = f.contents()
                    except Exception:
                        pass
        self.eps = float(self.kv["qwen4exp.attention.layer_norm_rms_epsilon"])
        self.ple_off = [int(x) for x in self.kv["qwen4exp.ple.head_offsets"]]
        self.ple_voc = [int(x) for x in self.kv["qwen4exp.ple.head_vocab_sizes"]]
        self.recr = [(i + 1) % 4 != 0 for i in range(NL)]
        self.wc = {}
        self.ec = collections.OrderedDict(); self.ec_cap = expert_cache
        self.use = np.zeros((NL, 512), np.int64)
        self.last_sel = np.zeros((NL, 10), np.int16)
        self.t_deq = 0.0
        self.reset()

    def reset(self):
        self.S = [np.zeros((48, 128, 128), np.float32) if self.recr[i] else None for i in range(NL)]
        self.conv = [np.zeros((3, 10240), np.float32) if self.recr[i] else None for i in range(NL)]
        self.K = [[] for _ in range(NL)]; self.V = [[] for _ in range(NL)]
        self.ple_hist = np.zeros((9, HC * E), np.float32)
        self.toks = []

    def W(self, name):                       # dense weight as float32 [out, in], dequantized once
        w = self.wc.get(name)
        if w is None:
            t = self.t[name]
            w = np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
            self.wc[name] = w
        return w

    def expert(self, il, e):                 # (gate, up, down) of one expert, float32
        key = (il, e)
        m = self.ec.get(key)
        if m is None:
            t0 = time.perf_counter()
            m = []
            for kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                t = self.t[f"blk.{il}.{kind}.weight"]
                m.append(np.ascontiguousarray(quants.dequantize(t.data[e], t.tensor_type), dtype=np.float32))
            self.t_deq += time.perf_counter() - t0
            self.ec[key] = m
            if len(self.ec) > self.ec_cap:
                self.ec.popitem(last=False)
        else:
            self.ec.move_to_end(key)
        return m

    def hc_mix(self, res, pre):              # res [4, 2560] -> block input [2560], scatter weights [4] or None
        xn = rms(res) * self.W(pre + "_norm.weight").reshape(HC, E)
        flat = xn.reshape(-1)
        lo = silu(self.W(pre + "_down.weight") @ flat / HC)
        gate = (self.W(pre + "_up.weight") @ lo).reshape(HC, E)
        mixed = np.mean(xn * sigmoid(gate), axis=0)
        inj = self.W(pre + "_inject.weight") @ flat / HC if (pre + "_inject.weight") in self.t else None
        return mixed, inj

    def ple(self, res, tok):
        ctx = [tok]; cut = False
        for s in (1, 2):
            t = self.toks[-s] if len(self.toks) >= s and not cut else -1
            cut = cut or t < 0 or t == PLE_EOS
            ctx.append(PLE_EOS if cut else t)
        rows = []
        for n in (2, 3):
            mixed = (ctx[0] * PLE_MULT[0]) & M64
            for j in range(1, n):
                mixed ^= (ctx[j] * PLE_MULT[j]) & M64
            for g in range(8):
                h = (n - 2) * 8 + g
                rows.append(mixed % self.ple_voc[h] + self.ple_off[h])
        t = self.t["per_layer_token_embd.weight"]
        emb = np.concatenate([quants.dequantize(np.ascontiguousarray(t.data[r:r + 1]), t.tensor_type).reshape(-1) for r in rows]).astype(np.float32)
        p = f"blk.{PLE_LAYER}."
        key = rms((self.W(p + "ple_key.weight") @ emb).reshape(HC, E)) * self.W(p + "ple_norm_key.weight").reshape(HC, E)
        value = self.W(p + "ple_value.weight") @ emb
        query = rms(res) * self.W(p + "ple_norm_query.weight").reshape(HC, E)
        s = np.sum(key * query, axis=1) / np.sqrt(E)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = value[None, :] * gate[:, None]
        normalized = (rms(gated) * self.W(p + "ple_norm_conv.weight").reshape(HC, E)).reshape(-1)
        w = self.W(p + "ple_conv1d.weight")                      # [channel, tap]
        padded = np.concatenate([self.ple_hist, normalized[None, :]], axis=0)   # 10 rows, newest last
        out = sum(w[:, k] * padded[9 - (3 - k) * 3] for k in range(4))
        self.ple_hist = padded[1:]
        return res + gated + silu(out).reshape(HC, E)

    def linear(self, x, il):                 # gated delta net, one token
        p = f"blk.{il}."
        qkv = self.W(p + "attn_qkv.weight") @ x
        z = self.W(p + "attn_gate.weight") @ x
        beta = sigmoid(self.W(p + "ssm_beta.weight") @ x)
        al = self.W(p + "ssm_alpha.weight") @ x + self.W(p + "ssm_dt.bias")
        eg = np.exp(np.logaddexp(0.0, al) * self.W(p + "ssm_a"))
        win = np.concatenate([self.conv[il], qkv[None, :]], axis=0)        # 4 rows, newest last
        w = self.W(p + "ssm_conv1d.weight")                               # [channel, tap]
        c = silu(np.einsum("kc,ck->c", win, w))
        self.conv[il] = win[1:]
        q = c[:2048].reshape(16, 128); k = c[2048:4096].reshape(16, 128); v = c[4096:].reshape(48, 128)
        q = q / np.sqrt(np.sum(q * q, axis=1, keepdims=True) + EPS)
        k = k / np.sqrt(np.sum(k * k, axis=1, keepdims=True) + EPS)
        hk = np.arange(48) % 16                                             # value head -> key head
        kh, qh = k[hk], q[hk] * (1.0 / np.sqrt(128.0))
        S = self.S[il]
        sk = np.einsum("hjk,hk->hj", S, kh)
        d = (v - eg[:, None] * sk) * beta[:, None]
        S = S * eg[:, None, None] + d[:, :, None] * kh[:, None, :]
        self.S[il] = S.astype(np.float32)
        o = np.einsum("hjk,hk->hj", S, qh)
        o = rms(o) * self.W(p + "ssm_norm.weight") * sigmoid(z.reshape(48, 128))
        return self.W(p + "ssm_out.weight") @ o.reshape(-1).astype(np.float32)

    def rope(self, x, pos):                  # first 64 dims of each head, pairs (i, i + 32)
        th = pos * (1e7 ** (-np.arange(32) / 32.0))
        c, s = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
        y = x.copy()
        a, b = x[:, :32], x[:, 32:64]
        y[:, :32] = a * c - b * s
        y[:, 32:64] = a * s + b * c
        return y

    def attn(self, x, il, pos):              # dense gated attention, 24 heads over 2 KV heads
        p = f"blk.{il}."
        qf = (self.W(p + "attn_q.weight") @ x).reshape(24, 512)
        q = self.rope(rms(qf[:, :256]) * self.W(p + "attn_q_norm.weight"), pos)
        gate = qf[:, 256:]
        k = self.rope(rms((self.W(p + "attn_k.weight") @ x).reshape(2, 256)) * self.W(p + "attn_k_norm.weight"), pos)
        v = (self.W(p + "attn_v.weight") @ x).reshape(2, 256)
        self.K[il].append(k); self.V[il].append(v)
        Kc = np.stack(self.K[il]); Vc = np.stack(self.V[il])               # [T, 2, 256]
        out = np.zeros((24, 256), np.float32)
        for h in range(24):
            g = h // 12
            sc = Kc[:, g, :] @ q[h] * (1.0 / 16.0)
            pr = np.exp(sc - sc.max()); pr /= pr.sum()
            out[h] = pr @ Vc[:, g, :]
        out = out * sigmoid(gate)
        return self.W(p + "attn_output.weight") @ out.reshape(-1)

    def ffn(self, x, il):
        p = f"blk.{il}."
        lg = self.W(p + "ffn_gate_inp.weight") @ x
        top = np.argsort(-lg)[:10]
        self.last_sel[il] = top
        w = np.exp(lg[top] - lg[top].max()); w /= w.sum()
        y = np.zeros(E, np.float32)
        for e, we in zip(top, w):
            g, u, dn = self.expert(il, int(e))
            y += we * (dn @ (silu(g @ x) * (u @ x)))
            self.use[il, e] += 1
        hs = silu(self.W(p + "ffn_gate_shexp.weight") @ x) * (self.W(p + "ffn_up_shexp.weight") @ x)
        ys = (self.W(p + "ffn_down_shexp.weight") @ hs) * sigmoid(float(self.W(p + "ffn_gate_inp_shexp.weight") @ x))
        return y + ys

    def step(self, tok, want_logits=True):
        pos = len(self.toks)
        t = self.t["token_embd.weight"]
        x = quants.dequantize(np.ascontiguousarray(t.data[tok:tok + 1]), t.tensor_type).reshape(-1).astype(np.float32)
        res = np.tile(x, (HC, 1))
        for il in range(NL):
            if il == PLE_LAYER:
                res = self.ple(res, tok)
            mixed, inj = self.hc_mix(res, f"blk.{il}.hc_attn")
            out = self.linear(mixed, il) if self.recr[il] else self.attn(mixed, il, pos)
            res = res + out[None, :] * (2.0 * sigmoid(inj))[:, None]
            mixed, inj = self.hc_mix(res, f"blk.{il}.hc_ffn")
            out = self.ffn(mixed.astype(np.float32), il)
            res = (res + out[None, :] * (2.0 * sigmoid(inj))[:, None]).astype(np.float32)
            if getattr(self, "dump", None) is not None:
                self.dump.append(res.copy())
        self.toks.append(tok)
        if not want_logits:
            return None
        mixed, _ = self.hc_mix(res, "output_hc")
        return self.W("output.weight") @ mixed.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DIR); ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--ids"); ap.add_argument("--n", type=int, default=12); ap.add_argument("--stats"); ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--feed", help="comma separated text files to feed for routing statistics"); ap.add_argument("--max", type=int, default=250)
    ap.add_argument("--cache", type=int, default=1500, help="experts kept dequantized (about 20 MB each)")
    ap.add_argument("--dump", help="npz: residual after every layer and logits for the last prompt token")
    a = ap.parse_args()
    from spillway.native import gguf_meta
    from spillway.native.tokenizer import Tokenizer
    first = sorted(glob.glob(a.dir + r"\*.gguf"))[0]
    tok = Tokenizer(gguf_meta.read(first, tensors=False))
    ids = [int(x) for x in a.ids.split(",")] if a.ids else tok.encode(a.prompt)
    t0 = time.time()
    m = Ref(a.dir, expert_cache=a.cache)
    if a.feed:          # routing statistics: feed real text (teacher forced), log the experts every token picks
        feed = []
        for f in a.feed.split(","):
            feed += tok.encode(Path(f).read_text(encoding="utf-8", errors="replace"))[:a.max]
        print(f"feeding {len(feed)} tokens from {a.feed}", flush=True)
        sel = []
        for i, t in enumerate(feed):
            t1 = time.time()
            m.step(t, want_logits=False)
            sel.append(m.last_sel.copy())
            if (i + 1) % 10 == 0 or i + 1 == len(feed):
                np.savez(a.stats or "q4_use.npz", use=m.use, sel=np.stack(sel), toks=np.array(feed[:i + 1]))
                print(f"  {i + 1} tokens, last {time.time() - t1:.1f} s, experts touched {int((m.use > 0).sum())}, dequant {m.t_deq:.0f} s", flush=True)
        return
    print(f"opened in {time.time() - t0:.1f} s; prompt ids {ids}", flush=True)
    lg = None
    for i, t in enumerate(ids):
        t1 = time.time()
        if a.dump and i == len(ids) - 1:
            m.dump = []
        lg = m.step(t, want_logits=i == len(ids) - 1)
        if a.dump and i == len(ids) - 1:        # residual after every layer for the last prompt token, and its logits
            np.savez(a.dump, res=np.stack(m.dump).reshape(NL, -1), logits=lg, ids=np.array(ids))
            m.dump = None
        print(f"  prompt token {i} ({t}) {time.time() - t1:.1f} s (dequant {m.t_deq:.1f} s total)", flush=True)
    out = []
    for i in range(a.n):
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr)[:a.top]
        print(f"step {i}: " + "  ".join(f"{int(k)}={pr[k]:.3f} {tok.decode([int(k)])!r}" for k in top), flush=True)
        nxt = int(top[0]); out.append(nxt)
        t1 = time.time()
        lg = m.step(nxt)
        print(f"   {time.time() - t1:.1f} s", flush=True)
    print("TEXT:", repr(tok.decode(ids + out)))
    print(f"experts touched: {int((m.use > 0).sum())} of {NL * 512}; uses {int(m.use.sum())}")
    if a.stats:
        np.save(a.stats, m.use)


if __name__ == "__main__":
    main()
