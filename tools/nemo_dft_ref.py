"""Reference for Nemotron's drafter (arch dflash, LiLiCorr variant) in numpy, written from llama.cpp at e5cd6e3
(src/models/dflash.cpp, dflash2.cpp, lilicorr.cpp, common/speculative.cpp). Plain and slow on purpose.
Input: the taps the engine wrote (--taps), the token sequence, the drafter file and the main model file (token
embeddings and output head). For each test point p it injects tokens 0..p-1, drafts from token p and compares the
draft with the tokens that really follow.
usage: nemo_dft_ref.py DRAFTER.gguf MODEL.gguf TAPS.bin --seq 1,2,3,... [--points 20,30] [--pmin 0]"""
import argparse, time
import numpy as np
from gguf import GGUFReader, quants

ap = argparse.ArgumentParser()
ap.add_argument("drafter"); ap.add_argument("model"); ap.add_argument("taps")
ap.add_argument("--dump", default=""); ap.add_argument("--hdump", default=""); ap.add_argument("--seq", required=True); ap.add_argument("--points", default=""); ap.add_argument("--pmin", type=float, default=0.0)
a = ap.parse_args()
t0 = time.time()


def silu(x): return x / (1.0 + np.exp(-x))
def rms(x, w, eps): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w
def l2(x, eps): return x / np.maximum(np.sqrt((x * x).sum(-1, keepdims=True)), eps)


class File:
    def __init__(self, path):
        self.r = GGUFReader(path); self.T = {t.name: t for t in self.r.tensors}; self.c = {}
    def key(self, k):
        f = self.r.fields.get(k); return None if f is None else f.contents()
    def raw(self, name):
        w = self.c.get(name)
        if w is None:
            t = self.T[name]
            if t.tensor_type.name == "BF16":
                u = np.asarray(t.data).view(np.uint8).ravel().view(np.uint16).astype(np.uint32) << 16
                w = u.view(np.float32).reshape(tuple(reversed([int(v) for v in t.shape])))
            else:
                w = np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
            self.c[name] = w
        return w
    def W(self, base):                               # a matrix [out][in] with its own scale, if it has one
        w = self.raw(base + ".weight")
        return w * float(self.raw(base + ".scale").ravel()[0]) if base + ".scale" in self.T else w
    def rows(self, name, idx):                       # some rows of a large matrix
        t = self.T[name]; n_in = int(t.shape[0]); per = t.data.shape[-1] if t.data.ndim > 1 else None
        d = np.asarray(t.data)
        if d.ndim == 2 and d.shape[0] == int(t.shape[1]):
            return np.ascontiguousarray(quants.dequantize(d[idx], t.tensor_type), dtype=np.float32).reshape(len(idx), n_in)
        return self.raw(name)[idx]


D, M = File(a.drafter), File(a.model)
E = int(D.key("dflash.embedding_length")); NL = int(D.key("dflash.block_count")); NH = int(D.key("dflash.attention.head_count"))
NKV = int(D.key("dflash.attention.head_count_kv")); HD = int(D.key("dflash.attention.key_length")); EPS = float(D.key("dflash.attention.layer_norm_rms_epsilon"))
BS = int(D.key("dflash.block_size")); KS = int(D.key("dflash.conv_kernel_size")); GS = int(D.key("dflash.conv_group_size"))
BASE = float(D.key("dflash.rope.freq_base")); LAYERS = [int(v) for v in D.key("dflash.target_layers")]
TOPK = int(D.key("lilicorr.candidate_topk")); LH = int(D.key("lilicorr.num_heads")); LL = int(D.key("lilicorr.num_layers"))
LHID = int(D.key("lilicorr.hidden_size")); VEPS = float(D.key("lilicorr.vector_eps")); LSC = float(D.key("lilicorr.logit_scale"))
MASK = D.key("tokenizer.ggml.mask_token_id")
if MASK is None: MASK = M.key("tokenizer.ggml.mask_token_id")
print(f"drafter: {NL} blocks, width {E}, block {BS}, taps at {LAYERS}, mask token {MASK}, top {TOPK}")
seq = [int(v) for v in a.seq.split(",")]
hd = np.fromfile(a.taps, np.int32, 3); taps = np.fromfile(a.taps, np.float32, offset=12).reshape(hd[0], hd[1] * hd[2])
assert hd[1] == len(LAYERS) and hd[2] == E and MASK is not None
OUT = M.raw("output.weight")                         # [vocab][E]
print(f"loaded in {time.time() - t0:.1f} s; {hd[0]} positions with taps")


def rope(x, pos):                                    # x [..., HD]; pairs (i, i + HD/2), angle pos * base^(-i / (HD/2))
    h = HD // 2; th = pos * BASE ** (-np.arange(h, dtype=np.float64) / h); c, s = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    x0, x1 = x[..., :h], x[..., h:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1)


def conv(x, dyn, base, side):                        # x [T][E]; dyn [T][2 sides * KS * groups]; base [side][tap][E]
    d = dyn.reshape(x.shape[0], 2, KS, E // GS)[:, side]            # [T][tap][group]
    w = np.repeat(d, GS, axis=-1) + base[side][None]               # [T][tap][E]
    out = w[:, 0] * x
    for tap in range(1, min(KS, x.shape[0])):
        prev = np.zeros_like(x); prev[tap:] = x[:-tap]
        out = out + w[:, tap] * prev
    return out


# inject: every position's taps -> context feature g, then keys and values for each drafter block
g = rms(taps @ D.W("fc").T, D.raw("enc.output_norm.weight"), EPS)
Kc, Vc = [], []
for il in range(NL):
    p = f"blk.{il}."
    k = rms((g @ D.W(p + "attn_k").T).reshape(-1, NKV, HD), D.raw(p + "attn_k_norm.weight"), EPS)
    Kc.append(np.stack([rope(k[i], i) for i in range(len(k))])); Vc.append((g @ D.W(p + "attn_v").T).reshape(-1, NKV, HD))

if a.dump:
    with open(a.dump, "wb") as f:
        np.int32(len(g)).tofile(f); g.astype(np.float32).tofile(f)
        for il in range(NL):
            Kc[il].astype(np.float32).tofile(f); Vc[il].astype(np.float32).tofile(f)
    print("dump ->", a.dump)


def draft(p):                                        # tokens 0..p-1 are in the cache; token p is the last accepted one
    toks = [seq[p]] + [MASK] * (BS - 1); pos = np.arange(p, p + BS)
    x = M.rows("token_embd.weight", toks)
    for il in range(NL):
        q_ = f"blk.{il}."
        n = rms(x, D.raw(q_ + "attn_norm.weight"), EPS); dyn = n @ D.W(q_ + "attn_conv_proj").T
        n = conv(n, dyn, D.raw(q_ + "attn_conv_base"), 0)
        Q = rms((n @ D.W(q_ + "attn_q").T).reshape(BS, NH, HD), D.raw(q_ + "attn_q_norm.weight"), EPS)
        K = rms((n @ D.W(q_ + "attn_k").T).reshape(BS, NKV, HD), D.raw(q_ + "attn_k_norm.weight"), EPS)
        V = (n @ D.W(q_ + "attn_v").T).reshape(BS, NKV, HD)
        Q = np.stack([rope(Q[i], pos[i]) for i in range(BS)]); K = np.stack([rope(K[i], pos[i]) for i in range(BS)])
        Ka = np.concatenate([Kc[il][:p], K]); Va = np.concatenate([Vc[il][:p], V]); sinks = D.raw(q_ + "attn_sinks.weight")
        att = np.zeros((BS, NH, HD), np.float32)
        for h in range(NH):
            kv = h // (NH // NKV)
            s = Q[:, h] @ Ka[:, kv].T / np.sqrt(HD); mx = s.max(-1, keepdims=True); e = np.exp(s - mx)
            att[:, h] = (e / (e.sum(-1, keepdims=True) + np.exp(sinks[h] - mx))) @ Va[:, kv]
        o = att.reshape(BS, NH * HD) @ D.W(q_ + "attn_output").T
        x1 = conv(o, dyn, D.raw(q_ + "attn_conv_base"), 1) + x
        m = rms(x1, D.raw(q_ + "ffn_norm.weight"), EPS); dyn2 = m @ D.W(q_ + "ffn_conv_proj").T
        m = conv(m, dyn2, D.raw(q_ + "ffn_conv_base"), 0)
        f = (silu(m @ D.W(q_ + "ffn_gate").T) * (m @ D.W(q_ + "ffn_up").T)) @ D.W(q_ + "ffn_down").T
        x = conv(f, dyn2, D.raw(q_ + "ffn_conv_base"), 1) + x1
    hid = rms(x, D.raw("output_norm.weight"), EPS)
    logits = hid @ OUT.T
    # the corrector: 7 slots x top candidates
    S = BS - 1; lg = logits[1:]
    cand = np.argsort(-lg, axis=-1, kind="stable")[:, :TOPK]
    z = lg - lg.max(-1, keepdims=True); pr_all = np.exp(z); pr_all /= pr_all.sum(-1, keepdims=True)
    pr = np.take_along_axis(pr_all, cand, -1); lp = np.log(pr); rank = np.tile(np.arange(TOPK, dtype=np.float32), (S, 1))
    feat = np.stack([lp, pr, lp - lp[:, :1], rank / max(TOPK - 1, 1), (rank == 0).astype(np.float32)], -1)       # [S][K][5]
    fm = feat - feat.mean(-1, keepdims=True); fs = fm / np.sqrt((fm * fm).mean(-1, keepdims=True) + 1e-5)
    fb = NL + LL
    fs = fs * D.raw(f"blk.{fb}.ffn_norm.weight") + D.raw(f"blk.{fb}.ffn_norm.bias")
    fs = silu(fs @ D.W(f"blk.{fb}.ffn_up").T + D.raw(f"blk.{fb}.ffn_up.bias")) @ D.W(f"blk.{fb}.ffn_down").T + D.raw(f"blk.{fb}.ffn_down.bias")
    emb = M.rows("token_embd.weight", cand.ravel().tolist()).reshape(S, TOPK, E)
    ts = emb @ D.W("lilicorr.token_proj").T + D.raw("lilicorr.token_proj.bias")
    ps = hid[1:] @ D.W("lilicorr.pass_hidden_proj").T + D.raw("lilicorr.pass_hidden_proj.bias")
    xn = ts + ps[:, None] + fs + D.raw("lilicorr.slot_embedding.weight")[:, None] + D.raw("lilicorr.rank_embedding.weight")[None]
    xn = xn.reshape(S * TOPK, LHID)
    anc = g[p - 1] @ D.W("lilicorr.context_proj").T + D.raw("lilicorr.context_proj.bias")
    hd_ = LHID // LH; bias = D.raw("lilicorr.attention_bias.bias")           # [head][query][key]
    for i in range(LL):
        b_ = f"blk.{NL + i}."
        ai = rms(xn, D.raw(b_ + "attn_norm.weight"), EPS)
        qkv = ai @ D.raw(f"lilicorr.layers.{i}.attn.in_proj.weight").T + D.raw(f"lilicorr.layers.{i}.attn.in_proj.bias")
        q, k, v = [qkv[:, j * LHID:(j + 1) * LHID].reshape(-1, LH, hd_) for j in range(3)]
        o = np.zeros_like(q)
        for h in range(LH):
            s = q[:, h] @ k[:, h].T / np.sqrt(hd_) + bias[h]; e = np.exp(s - s.max(-1, keepdims=True))
            o[:, h] = (e / e.sum(-1, keepdims=True)) @ v[:, h]
        xn = xn + o.reshape(-1, LHID) @ D.W(b_ + "attn_output").T + D.raw(b_ + "attn_output.bias")
        mi = rms(xn, D.raw(b_ + "ffn_norm.weight"), EPS)
        xn = xn + silu(mi @ D.W(b_ + "ffn_up").T + D.raw(b_ + "ffn_up.bias")) @ D.W(b_ + "ffn_down").T + D.raw(b_ + "ffn_down.bias")
    xn = rms(xn, D.raw("lilicorr.output_norm.weight"), EPS); anc = rms(anc, D.raw("lilicorr.anchor_norm.weight"), EPS)
    fin = np.concatenate([xn, np.tile(anc, (len(xn), 1)), xn * anc], -1)
    fac = silu(fin @ D.raw("lilicorr.factor_input_proj.weight").T + D.raw("lilicorr.factor_input_proj.bias"))
    vo = l2(fac @ D.raw("lilicorr.out_head.weight").T + D.raw("lilicorr.out_head.bias"), VEPS).reshape(S, TOPK, -1)
    vi = l2(fac @ D.raw("lilicorr.in_head.weight").T + D.raw("lilicorr.in_head.bias"), VEPS).reshape(S, TOPK, -1)
    ao = l2(anc @ D.raw("lilicorr.anchor_out_head.weight").T + D.raw("lilicorr.anchor_out_head.bias"), VEPS)
    out, conf, pred = [], [], 0
    for s_ in range(S):
        sc = LSC * (vi[s_] @ ao) if s_ == 0 else LSC * (vi[s_] @ vo[s_ - 1][pred])
        pred = int(np.argmax(sc)); pb = 1.0 / np.exp(sc - sc[pred]).sum()
        if a.pmin > 0 and pb < a.pmin: break
        out.append(int(cand[s_][pred])); conf.append(float(pb))
    return out, conf, [int(v) for v in cand[:, 0]], hid


pts = [int(v) for v in a.points.split(",")] if a.points else list(range(12, min(len(seq) - BS, hd[0]), 9))
tot = ok_chain = ok_first = ok_plain = 0; per_slot = np.zeros(BS - 1, int)
for p in pts:
    t1 = time.time(); d, c, top1, hid = draft(p); truth = seq[p + 1:p + BS]
    print(f"   top 1 at {p}: {top1}")
    if a.hdump and p == pts[0]: hid.astype(np.float32).tofile(a.hdump)
    n_ok = 0
    while n_ok < len(d) and d[n_ok] == truth[n_ok]: n_ok += 1
    n_pl = 0
    while n_pl < len(top1) and top1[n_pl] == truth[n_pl]: n_pl += 1
    for i in range(len(d)): per_slot[i] += d[i] == truth[i]
    tot += 1; ok_chain += n_ok; ok_plain += n_pl; ok_first += n_ok > 0
    print(f"p={p}: draft {d} | truth {truth} | right from the start: {n_ok} (top 1 only: {n_pl}) | conf {' '.join(f'{v:.2f}' for v in c)} | {time.time() - t1:.1f} s")
print(f"{tot} points: first draft right {ok_first}/{tot}; tokens right from the start per call {ok_chain / max(tot, 1):.2f} (top 1 without the corrector {ok_plain / max(tot, 1):.2f}); right per slot {per_slot.tolist()}")
