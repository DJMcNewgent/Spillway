"""Reference forward pass for Nemotron 3.5 Bolt (nemotron_h_moe) in numpy, one token at a time, written from
llama.cpp's graph (src/models/nemotron-h.cpp, mamba-base.cpp, build_moe_ffn at e5cd6e3). Slow and plain on purpose:
this is what the native engine is checked against.
usage: nemo_ref.py MODEL.gguf --ids 1,2,3 [--n 6] [--dump FILE]"""
import argparse, sys, time
import numpy as np
from gguf import GGUFReader, quants


def silu(x): return x / (1.0 + np.exp(-x))
def softplus(x): return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Ref:
    def __init__(self, path):
        self.r = GGUFReader(path)
        self.T = {t.name: t for t in self.r.tensors}
        kv = {}
        for f in self.r.fields.values():
            if f.name.startswith("nemotron_h_moe."):
                try:
                    kv[f.name.split(".", 1)[1]] = f.contents()
                except Exception:
                    pass
        self.kv = kv
        self.NL, self.E = int(kv["block_count"]), int(kv["embedding_length"])
        self.ff, self.nkv = list(kv["feed_forward_length"]), list(kv["attention.head_count_kv"])
        self.used = list(kv["expert_used_count"])
        self.NH, self.HD = int(kv["attention.head_count"]), int(kv["attention.key_length"])
        self.eps = float(kv["attention.layer_norm_rms_epsilon"])
        self.d_inner, self.d_state = int(kv["ssm.inner_size"]), int(kv["ssm.state_size"])
        self.n_group, self.n_sh, self.d_conv = int(kv["ssm.group_count"]), int(kv["ssm.time_step_rank"]), int(kv["ssm.conv_kernel"])
        self.wscale = float(kv.get("expert_weights_scale", 1.0))
        self.cache = {}
        self.kind = ["ssm" if self.nkv[i] == 0 and self.ff[i] == 0 else "attn" if self.ff[i] == 0 else "ffn" for i in range(self.NL)]
        self.reset()

    def reset(self):
        ch = self.d_inner + 2 * self.n_group * self.d_state
        self.conv = {i: np.zeros((self.d_conv - 1, ch), np.float32) for i in range(self.NL) if self.kind[i] == "ssm"}
        self.state = {i: np.zeros((self.n_sh, self.d_inner // self.n_sh, self.d_state), np.float32) for i in range(self.NL) if self.kind[i] == "ssm"}
        self.K = {i: [] for i in range(self.NL) if self.kind[i] == "attn"}
        self.V = {i: [] for i in range(self.NL) if self.kind[i] == "attn"}
        self.trace = []

    def W(self, name):
        w = self.cache.get(name)
        if w is None:
            t = self.T[name]
            w = np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
            if t.tensor_type.name == "NVFP4":          # kept as half to save memory: these values are exact in half precision
                w = w.astype(np.float16)
            self.cache[name] = w
        return w.astype(np.float32) if w.dtype == np.float16 else w

    def expert(self, name, e):                       # one expert's matrix [out][in]
        key = (name, e)
        w = self.cache.get(key)
        if w is None:
            t = self.T[name]
            w = self.cache[key] = np.ascontiguousarray(quants.dequantize(np.ascontiguousarray(t.data[e]), t.tensor_type), dtype=np.float32)
        return w

    def rms(self, x): return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)

    def ssm(self, il, h):
        p = f"blk.{il}."
        di, ds, ng, nh = self.d_inner, self.d_state, self.n_group, self.n_sh
        zx = (self.W(p + "ssm_in.weight") @ h) * self.W(p + "ssm_in.scale")[0]
        z, xbc, dt = zx[:di], zx[di:di + di + 2 * ng * ds], zx[di + di + 2 * ng * ds:]
        win = np.concatenate([self.conv[il], xbc[None, :]], axis=0)              # [d_conv][channels], oldest first
        self.conv[il] = win[1:].copy()
        xc = silu(np.sum(win.T * self.W(p + "ssm_conv1d.weight"), axis=1) + self.W(p + "ssm_conv1d.bias"))
        x = xc[:di].reshape(nh, di // nh)
        B, C = xc[di:di + ng * ds].reshape(ng, ds), xc[di + ng * ds:].reshape(ng, ds)
        dtsp = softplus(dt + self.W(p + "ssm_dt.bias"))
        dA = np.exp(dtsp * self.W(p + "ssm_a").reshape(-1))
        g = np.arange(nh) // (nh // ng)
        s = self.state[il] * dA[:, None, None] + (x * dtsp[:, None])[:, :, None] * B[g][:, None, :]
        self.state[il] = s.astype(np.float32)
        y = np.einsum("hdc,hc->hd", s, C[g]) + x * self.W(p + "ssm_d").reshape(-1)[:, None]
        y = (silu(z) * y.reshape(-1)).reshape(ng, di // ng)
        y = self.rms(y) * self.W(p + "ssm_norm.weight")
        return (self.W(p + "ssm_out.weight") @ y.reshape(-1).astype(np.float32)) * self.W(p + "ssm_out.scale")[0]

    def attn(self, il, h):
        p = f"blk.{il}."
        NH, HD, NKV = self.NH, self.HD, self.nkv[il]
        q = (self.W(p + "attn_q.weight") @ h).reshape(NH, HD)
        self.K[il].append((self.W(p + "attn_k.weight") @ h).reshape(NKV, HD))
        self.V[il].append((self.W(p + "attn_v.weight") @ h).reshape(NKV, HD))
        Kc, Vc = np.stack(self.K[il]), np.stack(self.V[il])                    # [pos][NKV][HD]
        out = np.zeros((NH, HD), np.float32)
        for hh in range(NH):
            g = hh // (NH // NKV)
            sc = (Kc[:, g, :] @ q[hh]) / np.sqrt(HD)
            w = np.exp(sc - sc.max()); w /= w.sum()
            out[hh] = w @ Vc[:, g, :]
        return self.W(p + "attn_output.weight") @ out.reshape(-1)

    def ffn(self, il, h):
        p = f"blk.{il}."
        probs = 1.0 / (1.0 + np.exp(-(self.W(p + "ffn_gate_inp.weight") @ h)))
        sel = np.argsort(-(probs + self.W(p + "exp_probs_b.bias")), kind="stable")[:self.used[il]]
        w = probs[sel] / max(float(probs[sel].sum()), 6.103515625e-5) * self.wscale
        self.last_sel = sel
        lat = self.W(p + "ffn_latent_down.weight") @ h
        moe = np.zeros_like(lat)
        for e, we in zip(sel, w):
            a = np.maximum(self.expert(p + "ffn_up_exps.weight", int(e)) @ lat, 0.0) ** 2
            moe += we * (self.expert(p + "ffn_down_exps.weight", int(e)) @ a)
        sh = self.W(p + "ffn_down_shexp.weight") @ (np.maximum(self.W(p + "ffn_up_shexp.weight") @ h, 0.0) ** 2)
        return self.W(p + "ffn_latent_up.weight") @ moe + sh

    def step(self, tok, keep=False):
        x = self.W("token_embd.weight")[tok].astype(np.float32).copy()
        for il in range(self.NL):
            h = (self.rms(x) * self.W(f"blk.{il}.attn_norm.weight")).astype(np.float32)
            x = x + getattr(self, self.kind[il])(il, h).astype(np.float32)
            if keep:
                self.trace.append(x.copy())
        hn = (self.rms(x) * self.W("output_norm.weight")).astype(np.float32)
        self.hn = hn
        return self.W("output.weight") @ hn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--ids", required=True); ap.add_argument("--n", type=int, default=6); ap.add_argument("--dump")
    a = ap.parse_args()
    t0 = time.time()
    m = Ref(a.model)
    ids = [int(x) for x in a.ids.split(",")]
    print("kinds:", "".join({"ssm": "S", "attn": "A", "ffn": "F"}[k] for k in m.kind), flush=True)
    lg = None
    for i, t in enumerate(ids):
        lg = m.step(t, keep=(i == len(ids) - 1))
        if i == 0:
            print(f"first token done after {time.time() - t0:.0f} s (weights unpacked on first use)", flush=True)
    if a.dump:
        np.concatenate([np.stack(m.trace).reshape(-1), lg.astype(np.float32)]).astype(np.float32).tofile(a.dump)
        print(f"dump: {len(m.trace)} block outputs and {lg.size} logits of the last prompt token -> {a.dump}")
    out = []
    for s in range(a.n):
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr)[:5]
        print(f"step {s}: " + "  ".join(f"{int(i)} {pr[i]:.3f}" for i in top), flush=True)
        out.append(int(top[0]))
        if s + 1 < a.n:
            lg = m.step(out[-1])
    print("out:", ",".join(str(t) for t in out))
    print(f"total {time.time() - t0:.0f} s")
