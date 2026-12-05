"""Slow numpy reference of the gemma4 forward pass (Gemma 4 26B A4B), one token at a time.
Specification: project doc milestone-35 (transcribed from llama.cpp src/models/gemma4.cpp, upstream e5cd6e3).
Dense weights are dequantized once and kept (about 8 GB of RAM); experts are dequantized when a token selects them.

usage: g4_ref.py MODEL.gguf --ids 2,818,5279,... [--n 6] [--dump out.npz]"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, quants

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.model import read_header_kv  # noqa: E402


def gelu(x): return 0.5 * x * (1.0 + np.tanh(0.79788456080286535588 * x * (1.0 + 0.044715 * x * x)))


class Ref:
    def __init__(self, path):
        self.t = {t.name: t for t in GGUFReader(path).tensors}
        kv = read_header_kv(path)
        g = lambda k, d=None: kv.get("gemma4." + k, d)
        self.NL, self.E, self.NH = int(g("block_count")), int(g("embedding_length")), int(g("attention.head_count"))
        self.hkv = [int(x) for x in g("attention.head_count_kv")]
        self.swa = [bool(x) for x in g("attention.sliding_window_pattern")]
        self.window = int(g("attention.sliding_window"))
        self.hd, self.hd_swa = int(g("attention.key_length")), int(g("attention.key_length_swa"))
        self.base, self.base_swa = float(g("rope.freq_base")), float(g("rope.freq_base_swa"))
        self.eps = float(g("attention.layer_norm_rms_epsilon"))
        self.NU = int(g("expert_used_count"))
        self.cap = float(g("final_logit_softcapping", 0.0))
        self.wc = {}
        self.K = [[] for _ in range(self.NL)]; self.V = [[] for _ in range(self.NL)]
        self.pos = 0
        self.last_sel = np.zeros((self.NL, self.NU), np.int32)

    def rms(self, x): return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def W(self, name):
        w = self.wc.get(name)
        if w is None:
            t = self.t[name]
            w = np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
            self.wc[name] = w
        return w

    def rope(self, x, pos, base, factors):                 # NEOX pairs (i, i + n/2) over the whole head
        n = x.shape[1]; half = n // 2
        ang = pos * base ** (-2.0 * np.arange(half) / n)
        if factors is not None:
            ang = ang / factors
        c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        a, b = x[:, :half], x[:, half:]
        return np.concatenate([a * c - b * s, a * s + b * c], axis=1)

    def attn(self, h, il):
        p, swa, nkv = f"blk.{il}.", self.swa[il], self.hkv[il]
        hd = self.hd_swa if swa else self.hd
        base, fac = (self.base_swa, None) if swa else (self.base, self.W("rope_freqs.weight").astype(np.float64))
        q = self.rope(self.rms((self.W(p + "attn_q.weight") @ h).reshape(self.NH, hd)) * self.W(p + "attn_q_norm.weight"), self.pos, base, fac)
        kraw = (self.W(p + "attn_k.weight") @ h).reshape(nkv, hd)
        k = self.rope(self.rms(kraw) * self.W(p + "attn_k_norm.weight"), self.pos, base, fac)
        vraw = (self.W(p + "attn_v.weight") @ h).reshape(nkv, hd) if (p + "attn_v.weight") in self.t else kraw
        self.K[il].append(k.astype(np.float32)); self.V[il].append(self.rms(vraw).astype(np.float32))
        lo = max(0, len(self.K[il]) - self.window) if swa else 0
        Kc, Vc = np.stack(self.K[il][lo:]), np.stack(self.V[il][lo:])
        out = np.zeros((self.NH, hd), np.float32)
        for hh in range(self.NH):
            g = hh // (self.NH // nkv)
            sc = Kc[:, g, :] @ q[hh]                                   # no scaling
            pr = np.exp(sc - sc.max()); pr /= pr.sum()
            out[hh] = pr @ Vc[:, g, :]
        return self.W(p + "attn_output.weight") @ out.reshape(-1)

    def moe(self, ao, il):
        p = f"blk.{il}."
        lg = self.W(p + "ffn_gate_inp.weight") @ (self.rms(ao) / np.sqrt(float(self.E)) * self.W(p + "ffn_gate_inp.scale"))
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr, kind="stable")[:self.NU]
        self.last_sel[il] = top
        v = getattr(self, "var", 0)
        if v == 7:
            lg = self.W(p + "ffn_gate_inp.weight") @ (self.rms(ao) * self.W(p + "ffn_gate_inp.scale"))
            pr = np.exp(lg - lg.max()); pr /= pr.sum(); top = np.argsort(-pr, kind="stable")[:self.NU]
        w = pr[top] if v == 4 else pr[top] / max(pr[top].sum(), 6.103515625e-5)
        x = (self.rms(ao) * self.W(p + "pre_ffw_norm_2.weight")).astype(np.float32)
        tg, td, sc = self.t[p + "ffn_gate_up_exps.weight"], self.t[p + "ffn_down_exps.weight"], self.W(p + "ffn_down_exps.scale")
        y = np.zeros(self.E, np.float32)
        for e, we in zip(top, w):
            gu = np.asarray(quants.dequantize(tg.data[e], tg.tensor_type), dtype=np.float32)
            dn = np.asarray(quants.dequantize(td.data[e], td.tensor_type), dtype=np.float32)
            n = gu.shape[0] // 2
            s = 1.0 if v == 1 else (1.0 / sc[e] if v == 2 else sc[e])
            ga, ub = (gu[n:], gu[:n]) if v == 3 else (gu[:n], gu[n:])
            y += we * s * (dn @ (gelu(ga @ x) * (ub @ x)).astype(np.float32))
        return self.rms(y) * self.W(p + "post_ffw_norm_2.weight")

    def step(self, tok, want_logits=True, dump=None):
        t = self.t["token_embd.weight"]
        x = quants.dequantize(np.ascontiguousarray(t.data[tok:tok + 1]), t.tensor_type).reshape(-1).astype(np.float32) * np.sqrt(float(self.E))
        for il in range(self.NL):
            p = f"blk.{il}."
            a = self.attn((self.rms(x) * self.W(p + "attn_norm.weight")).astype(np.float32), il)
            ao = (self.rms(a) * self.W(p + "post_attention_norm.weight") + x).astype(np.float32)
            h = (self.rms(ao) * self.W(p + "ffn_norm.weight")).astype(np.float32)
            mlp = self.W(p + "ffn_down.weight") @ (gelu(self.W(p + "ffn_gate.weight") @ h) * (self.W(p + "ffn_up.weight") @ h)).astype(np.float32)
            mlp = self.rms(mlp) * self.W(p + "post_ffw_norm_1.weight")
            cur = self.rms(mlp + self.moe(ao, il)) * self.W(p + "post_ffw_norm.weight") + ao
            x = (cur * self.W(p + "layer_output_scale.weight")).astype(np.float32)
            if getattr(self, "var", 0) == 9:        # sensitivity probe: relative noise of 1e-4 after every block
                x = (x * (1.0 + float(os.environ.get("G4_NOISE", "1e-4")) * self.rng.standard_normal(x.shape))).astype(np.float32)
            if dump is not None:
                dump["mix"].append(ao.copy()); dump["res"].append(x.copy())
        self.pos += 1
        self.last_h = (self.rms(x) * self.W("output_norm.weight")).astype(np.float32)
        if not want_logits:
            return None
        lg = self.W("token_embd.weight") @ (self.rms(x) * self.W("output_norm.weight")).astype(np.float32)
        return self.cap * np.tanh(lg / self.cap) if self.cap else lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--ids", required=True)
    ap.add_argument("--n", type=int, default=6); ap.add_argument("--top", type=int, default=5); ap.add_argument("--dump")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    t0 = time.time()
    m = Ref(a.model)
    print(f"opened in {time.time() - t0:.1f} s: {m.NL} layers, width {m.E}; prompt ids {ids}", flush=True)
    lg = None
    for i, t in enumerate(ids):
        t1 = time.time()
        last = i == len(ids) - 1
        d = {"mix": [], "res": []} if (a.dump and last) else None
        lg = m.step(t, want_logits=last, dump=d)
        if d is not None:
            np.savez(a.dump, mix=np.stack(d["mix"]), res=np.stack(d["res"]), logits=lg, ids=np.array(ids), sel=m.last_sel)
        print(f"  prompt token {i} ({t}) {time.time() - t1:.0f} s", flush=True)
    out = []
    for i in range(a.n):
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr)[:a.top]
        print(f"step {i}: " + "  ".join(f"{int(j)} {pr[j]:.3f}" for j in top), flush=True)
        out.append(int(top[0]))
        if i + 1 < a.n:
            lg = m.step(out[-1])
    print("ids:", out, flush=True)


if __name__ == "__main__":
    main()
