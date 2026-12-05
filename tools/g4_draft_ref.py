"""Numpy reference of the gemma4 assistant draft head (llama.cpp src/models/gemma4-assistant.cpp, upstream e5cd6e3)
on top of the Gemma 4 reference. Runs the prompt through the main model, then drafts N tokens and prints them next to
what the main model really produces. Query position offsets 0 and 1 are both tried, because the position convention
lives outside the model source.
usage: g4_draft_ref.py MODEL.gguf DRAFT.gguf --ids 2,818,... [--n 3] [--dump out.npz]"""
import argparse
import numpy as np
from gguf import GGUFReader, quants
from g4_ref import Ref, gelu


class Draft:
    def __init__(self, path, ref):
        r = GGUFReader(path)
        self.t = {t.name: t for t in r.tensors}
        self.ref, self.wc = ref, {}
        self.swa = [bool(x) for x in r.fields["gemma4-assistant.attention.sliding_window_pattern"].contents()]
        self.NL, self.NH = len(self.swa), int(r.fields["gemma4-assistant.attention.head_count"].contents())

    def W(self, name):
        w = self.wc.get(name)
        if w is None:
            t = self.t[name]
            w = self.wc[name] = np.ascontiguousarray(quants.dequantize(t.data, t.tensor_type), dtype=np.float32)
        return w

    def step(self, tok, h, qpos, ncache, dump=None):
        R = self.ref
        te = R.t["token_embd.weight"]
        emb = quants.dequantize(np.ascontiguousarray(te.data[tok:tok + 1]), te.tensor_type).reshape(-1).astype(np.float32) * np.sqrt(float(R.E))
        cur = self.W("nextn.pre_projection.weight") @ np.concatenate([emb, h]).astype(np.float32)
        for il in range(self.NL):
            p = f"blk.{il}."
            swa = self.swa[il]
            src = R.NL - 2 if swa else R.NL - 1
            hd, nkv = (R.hd_swa if swa else R.hd), R.hkv[src]
            base, fac = (R.base_swa, None) if swa else (R.base, self.W("rope_freqs.weight").astype(np.float64))
            hn = (R.rms(cur) * self.W(p + "attn_norm.weight")).astype(np.float32)
            q = R.rope(R.rms((self.W(p + "attn_q.weight") @ hn).reshape(self.NH, hd)) * self.W(p + "attn_q_norm.weight"), qpos, base, fac)
            lo = max(0, qpos + 1 - R.window) if swa else 0
            Kc, Vc = np.stack(R.K[src][lo:ncache]), np.stack(R.V[src][lo:ncache])
            out = np.zeros((self.NH, hd), np.float32)
            for hh in range(self.NH):
                g = hh // (self.NH // nkv)
                sc = Kc[:, g, :] @ q[hh]
                pr = np.exp(sc - sc.max()); pr /= pr.sum()
                out[hh] = pr @ Vc[:, g, :]
            a = self.W(p + "attn_output.weight") @ out.reshape(-1)
            ao = (R.rms(a) * self.W(p + "post_attention_norm.weight") + cur).astype(np.float32)
            h1 = (R.rms(ao) * self.W(p + "ffn_norm.weight")).astype(np.float32)
            f = self.W(p + "ffn_down.weight") @ (gelu(self.W(p + "ffn_gate.weight") @ h1) * (self.W(p + "ffn_up.weight") @ h1)).astype(np.float32)
            cur = ((R.rms(f) * self.W(p + "post_ffw_norm.weight") + ao) * self.W(p + "layer_output_scale.weight")).astype(np.float32)
            if dump is not None:
                dump.append(cur.copy())
        c = (R.rms(cur) * self.W("output_norm.weight")).astype(np.float32)
        return self.W("token_embd.weight") @ c, self.W("nextn.post_projection.weight") @ c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("draft"); ap.add_argument("--ids", required=True)
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--dump")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    m = Ref(a.model)
    for i, t in enumerate(ids):
        lg = m.step(t, want_logits=i == len(ids) - 1)
    tok, h0, p = int(lg.argmax()), m.last_h.copy(), len(ids) - 1      # tok belongs at position p + 1
    print(f"main model: next token {tok} (position {p + 1})", flush=True)
    d = Draft(a.draft, m)
    saved = {}
    for off in (0, 1):
        t, h, out, blocks = tok, h0, [], []
        for k in range(a.n):
            lgd, hn = d.step(t, h, p + off + k, len(ids), dump=blocks if k == 0 else None)
            if k == 0:
                saved[f"blocks{off}"] = np.stack(blocks); saved[f"logits{off}"] = lgd; saved[f"hnext{off}"] = hn
            pr = np.exp(lgd - lgd.max()); pr /= pr.sum()
            t, h = int(lgd.argmax()), hn
            out.append(f"{t} ({pr[t]:.3f})")
        print(f"draft, query position offset {off}: " + "  ".join(out), flush=True)
    if a.dump:
        np.savez(a.dump, h0=h0, tok=tok, **saved)
    real = []
    for k in range(a.n):
        lg = m.step(tok); tok = int(lg.argmax()); real.append(str(tok))
    print("main model really produces: " + "  ".join(real), flush=True)


if __name__ == "__main__":
    main()
