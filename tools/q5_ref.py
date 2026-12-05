"""Slow numpy reference of the qwen35 dense forward pass (Qwen3.8 27B and relatives), one token at a time.
Purpose: pin the math against llama.cpp before any CUDA is written, and give per layer values to check kernels against.
Same layer family as qwen35moe (the native engine) and qwen4exp (tools/q4_ref.py): a gated delta net in three of
every four layers, full gated attention in the fourth, here with a plain SwiGLU feed forward block.
Weights are dequantized on every use (nothing large is kept), so memory stays small and a token takes minutes.

usage: q5_ref.py MODEL.gguf [--prompt TEXT | --ids 1,2,3] [--n 6] [--dump out.npz]"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, quants

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header_kv  # noqa: E402


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def silu(x): return x * sigmoid(x)


class Ref:
    def __init__(self, path):
        self.t = {t.name: t for t in GGUFReader(path).tensors}
        kv = read_header_kv(path)
        a = kv["general.architecture"]
        g = lambda k, d=None: kv.get(f"{a}.{k}", d)
        self.NL = int(g("block_count")) - int(g("nextn_predict_layers", 0))
        self.E = int(g("embedding_length"))
        self.eps = float(g("attention.layer_norm_rms_epsilon", 1e-6))
        self.every = int(g("full_attention_interval", 4))
        self.NH, self.NKV, self.HD = int(g("attention.head_count")), int(g("attention.head_count_kv")), int(g("attention.key_length"))
        self.SD = int(g("ssm.state_size"))                               # 128: width of one delta net head
        self.NKH = int(g("ssm.group_count"))                             # 16 key (and query) heads
        self.NVH = int(g("ssm.time_step_rank"))                          # 48 value heads
        self.theta = float(g("rope.freq_base", 1e7))
        self.recr = [(i + 1) % self.every != 0 for i in range(self.NL)]
        self.small = {}
        self.t_deq = 0.0
        self.reset()

    def reset(self):
        qk = 2 * self.NKH * self.SD + self.NVH * self.SD
        self.S = [np.zeros((self.NVH, self.SD, self.SD), np.float32) if r else None for r in self.recr]
        self.conv = [np.zeros((3, qk), np.float32) if r else None for r in self.recr]
        self.K = [[] for _ in range(self.NL)]; self.V = [[] for _ in range(self.NL)]
        self.toks = []

    def rms(self, x): return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def W(self, name):                       # weight as float32 [out, in]; only small tensors are kept
        w = self.small.get(name)
        if w is None:
            t = self.t[name]
            t0 = time.perf_counter()
            w = np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
            self.t_deq += time.perf_counter() - t0
            if w.size < 4_000_000:
                self.small[name] = w
        return w

    def linear(self, x, il):                 # gated delta net, one token
        p, SD, NKH, NVH = f"blk.{il}.", self.SD, self.NKH, self.NVH
        qkv = self.W(p + "attn_qkv.weight") @ x
        z = self.W(p + "attn_gate.weight") @ x
        beta = sigmoid(self.W(p + "ssm_beta.weight") @ x)
        al = self.W(p + "ssm_alpha.weight") @ x + self.W(p + "ssm_dt.bias")
        eg = np.exp(np.logaddexp(0.0, al) * self.W(p + "ssm_a"))
        win = np.concatenate([self.conv[il], qkv[None, :]], axis=0)        # 4 rows, newest last
        c = silu(np.einsum("kc,ck->c", win, self.W(p + "ssm_conv1d.weight")))
        self.conv[il] = win[1:]
        nq = NKH * SD
        q = c[:nq].reshape(NKH, SD); k = c[nq:2 * nq].reshape(NKH, SD); v = c[2 * nq:].reshape(NVH, SD)
        q = q / np.sqrt(np.sum(q * q, axis=1, keepdims=True) + self.eps)
        k = k / np.sqrt(np.sum(k * k, axis=1, keepdims=True) + self.eps)
        hk = np.arange(NVH) % NKH                                          # value head -> key head
        kh, qh = k[hk], q[hk] * (1.0 / np.sqrt(float(SD)))
        S = self.S[il]
        d = (v - eg[:, None] * np.einsum("hjk,hk->hj", S, kh)) * beta[:, None]
        S = S * eg[:, None, None] + d[:, :, None] * kh[:, None, :]
        self.S[il] = S.astype(np.float32)
        o = np.einsum("hjk,hk->hj", S, qh)
        o = self.rms(o) * self.W(p + "ssm_norm.weight") * silu(z.reshape(NVH, SD))    # SiLU here; qwen4exp uses sigmoid
        return self.W(p + "ssm_out.weight") @ o.reshape(-1).astype(np.float32)

    def rope(self, x, pos):                  # first 64 dims of each head, pairs (i, i + 32)
        th = pos * (self.theta ** (-np.arange(32) / 32.0))
        c, s = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
        y = x.copy()
        a, b = x[:, :32], x[:, 32:64]
        y[:, :32] = a * c - b * s
        y[:, 32:64] = a * s + b * c
        return y

    def attn(self, x, il, pos):              # dense gated attention; each head's row is [query | gate]
        p, NH, NKV, HD = f"blk.{il}.", self.NH, self.NKV, self.HD
        qf = (self.W(p + "attn_q.weight") @ x).reshape(NH, 2 * HD)
        q = self.rope(self.rms(qf[:, :HD]) * self.W(p + "attn_q_norm.weight"), pos)
        gate = qf[:, HD:]
        k = self.rope(self.rms((self.W(p + "attn_k.weight") @ x).reshape(NKV, HD)) * self.W(p + "attn_k_norm.weight"), pos)
        v = (self.W(p + "attn_v.weight") @ x).reshape(NKV, HD)
        self.K[il].append(k); self.V[il].append(v)
        Kc = np.stack(self.K[il]); Vc = np.stack(self.V[il])
        out = np.zeros((NH, HD), np.float32)
        for h in range(NH):
            g = h // (NH // NKV)
            sc = Kc[:, g, :] @ q[h] * (1.0 / np.sqrt(float(HD)))
            pr = np.exp(sc - sc.max()); pr /= pr.sum()
            out[h] = pr @ Vc[:, g, :]
        return self.W(p + "attn_output.weight") @ (out * sigmoid(gate)).reshape(-1)

    def ffn(self, x, il):
        p = f"blk.{il}."
        h = silu(self.W(p + "ffn_gate.weight") @ x) * (self.W(p + "ffn_up.weight") @ x)
        return self.W(p + "ffn_down.weight") @ h.astype(np.float32)

    def step(self, tok, want_logits=True, dump=None):
        pos = len(self.toks)
        t = self.t["token_embd.weight"]
        x = quants.dequantize(np.ascontiguousarray(t.data[tok:tok + 1]), t.tensor_type).reshape(-1).astype(np.float32)
        for il in range(self.NL):
            h = (self.rms(x) * self.W(f"blk.{il}.attn_norm.weight")).astype(np.float32)
            x = x + (self.linear(h, il) if self.recr[il] else self.attn(h, il, pos))
            if dump is not None:
                dump["mix"].append(x.copy())
            h = (self.rms(x) * self.W(f"blk.{il}.post_attention_norm.weight")).astype(np.float32)
            x = (x + self.ffn(h, il)).astype(np.float32)
            if dump is not None:
                dump["res"].append(x.copy())
        self.toks.append(tok)
        if not want_logits:
            return None
        return self.W("output.weight") @ (self.rms(x) * self.W("output_norm.weight")).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--ids"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--dump", help="npz: values after the mixer and after the block of every layer, for the last prompt token")
    a = ap.parse_args()
    from spillway.native import gguf_meta
    from spillway.native.tokenizer import Tokenizer
    tok = Tokenizer(gguf_meta.read(a.model, tensors=False))
    ids = [int(x) for x in a.ids.split(",")] if a.ids else tok.encode(a.prompt)
    t0 = time.time()
    m = Ref(a.model)
    print(f"opened in {time.time() - t0:.1f} s: {m.NL} layers, width {m.E}, {m.NH} heads over {m.NKV}; prompt ids {ids}", flush=True)
    lg = None
    for i, t in enumerate(ids):
        t1 = time.time()
        last = i == len(ids) - 1
        d = {"mix": [], "res": []} if (a.dump and last) else None
        lg = m.step(t, want_logits=last, dump=d)
        if d is not None:
            np.savez(a.dump, mix=np.stack(d["mix"]), res=np.stack(d["res"]), logits=lg, ids=np.array(ids))
        print(f"  prompt token {i} ({t}) {time.time() - t1:.0f} s", flush=True)
    out = []
    for i in range(a.n):
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr)[:a.top]
        print(f"step {i}: " + "  ".join(f"{tok.decode([int(j)])!r} {pr[j]:.3f}" for j in top), flush=True)
        nxt = int(top[0]); out.append(nxt)
        if i + 1 < a.n:
            lg = m.step(nxt)
    print("text:", repr(tok.decode(out)), flush=True)


if __name__ == "__main__":
    main()
