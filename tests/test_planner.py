"""Planner sanity tests with synthetic models and hardware (no GPU or big files needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.hardware import Hardware, GPU, CPU, Memory
from spillway.model import ModelInfo, Tensor
from spillway.planner import plan, PlanOptions

GB = 1024 ** 3


def fake_moe(name, n_layer, n_expert, n_used, expert_gb_per_layer, core_gb_per_layer, embd, kv_heads,
             head_dim=128, shared_gb=0.0, embed_gb=1.0):
    t = []
    for i in range(n_layer):
        for typ, frac in (("gate", 1 / 3), ("up", 1 / 3), ("down", 1 / 3)):
            t.append(Tensor(f"blk.{i}.ffn_{typ}_exps.weight", int(expert_gb_per_layer * frac * GB), i, "expert"))
        t.append(Tensor(f"blk.{i}.attn_q.weight", int(core_gb_per_layer * 0.6 * GB), i, "layer"))
        t.append(Tensor(f"blk.{i}.attn_k.weight", int(core_gb_per_layer * 0.2 * GB), i, "layer"))
        t.append(Tensor(f"blk.{i}.attn_output.weight", int(core_gb_per_layer * 0.2 * GB), i, "layer"))
        if shared_gb:
            t.append(Tensor(f"blk.{i}.ffn_up_shexp.weight", int(shared_gb * GB), i, "shared"))
    t.append(Tensor("token_embd.weight", int(embed_gb * GB), None, "embed"))
    t.append(Tensor("output.weight", int(embed_gb * GB), None, "output"))
    return ModelInfo(path=name, files=[name], arch="test", name=name, n_layer=n_layer, n_embd=embd,
                     n_vocab=151936, n_ctx_train=131072, n_head=64, n_head_kv=[kv_heads] * n_layer,
                     head_dim_k=head_dim, head_dim_v=head_dim, kv_lora_rank=None, n_expert=n_expert,
                     n_expert_used=n_used, n_expert_shared=1 if shared_gb else 0,
                     attn_layers=list(range(n_layer)), tensors=t)


def fake_dense(name, n_layer, gb_per_layer, embd, kv_heads):
    t = []
    for i in range(n_layer):
        t.append(Tensor(f"blk.{i}.attn_q.weight", int(gb_per_layer * 0.3 * GB), i, "layer"))
        t.append(Tensor(f"blk.{i}.attn_k.weight", int(gb_per_layer * 0.05 * GB), i, "layer"))
        for typ in ("gate", "up", "down"):
            t.append(Tensor(f"blk.{i}.ffn_{typ}.weight", int(gb_per_layer * 0.65 / 3 * GB), i, "ffn"))
    t.append(Tensor("token_embd.weight", int(0.5 * GB), None, "embed"))
    t.append(Tensor("output.weight", int(0.5 * GB), None, "output"))
    return ModelInfo(path=name, files=[name], arch="test", name=name, n_layer=n_layer, n_embd=embd,
                     n_vocab=128256, n_ctx_train=131072, n_head=64, n_head_kv=[kv_heads] * n_layer,
                     head_dim_k=128, head_dim_v=128, kv_lora_rank=None, n_expert=0, n_expert_used=0,
                     n_expert_shared=0, attn_layers=list(range(n_layer)), tensors=t)


def hw(gpus_gb, ram_gb=128, bw=150, cores=32, display_first=False):
    gpus = [GPU(i, f"Fake {g}GB", "nvidia", int(g * 1024), int(g * 1024), 1000.0,
                display=(display_first and i == 0)) for i, g in enumerate(gpus_gb)]
    return Hardware("Linux", gpus,
                    CPU("Fake CPU", cores, cores * 2, True, True, True, False, 128),
                    Memory(ram_gb * 1024, int(ram_gb * 1024 * 0.9), 4, 4800, 4, bw, "test"))


MODELS = {
    # ~133 GB: 94 layers, 128 experts, 8 active (Qwen3-235B-A22B-like at Q4)
    "moe-235b": fake_moe("moe-235b", 94, 128, 8, 1.30, 0.075, 4096, 4),
    # ~63 GB: 36 layers, 128 experts, 4 active (gpt-oss-120b-like)
    "moe-120b": fake_moe("moe-120b", 36, 128, 4, 1.60, 0.07, 2880, 8, head_dim=64),
    # ~18 GB: 48 layers, 128 experts, 8 active (Qwen3-30B-A3B-like)
    "moe-30b": fake_moe("moe-30b", 48, 128, 8, 0.33, 0.03, 2048, 4, shared_gb=0.0, embed_gb=0.3),
    # ~42 GB dense 70B Q4
    "dense-70b": fake_dense("dense-70b", 80, 0.51, 8192, 8),
    # ~5 GB dense 8B
    "dense-8b": fake_dense("dense-8b", 32, 0.14, 4096, 8),
}
HW = {
    "8GB laptop": hw([8], ram_gb=32, bw=60, cores=8),
    "24GB single": hw([24], ram_gb=64, bw=70, cores=16),
    "3090Ti+4090": hw([24, 24], ram_gb=128, bw=150, cores=32, display_first=True),
    "no GPU": hw([], ram_gb=64, bw=70, cores=16),
}


def check(p):
    for d in p.devices:
        assert d.used_mb <= d.budget_mb + 1, f"{d.name} over budget: {d.used_mb} > {d.budget_mb}"
    s = p.settings
    if s["ts"]:
        assert len(s["ts"].split(",")) == len(p.devices)
    assert p.est_tps > 0
    assert s["ctx"] >= 4096
    from spillway.llama import render_args, default_caps
    argv = render_args(s, "m.gguf", default_caps())
    assert argv.count("-ot") <= 1, "llama.cpp keeps only the last -ot; rules must be comma-joined"


if __name__ == "__main__":
    import copy, time
    from spillway.llama import default_caps
    caps_new = default_caps()
    caps_old = dict(caps_new, moe_cache=False, spec_types=[], fit=False, load_mode=False, no_mmap=True)
    t0 = time.time()
    for capname, caps in (("new llama.cpp", caps_new), ("old llama.cpp", caps_old)):
        print(f"--- {capname}")
        for mn, m in MODELS.items():
            for hn, h in HW.items():
                p = plan(m, copy.deepcopy(h), PlanOptions(), caps)
                check(p)
                s = p.settings
                print(f"{mn:<10} {hn:<13} {p.strategy:<15} gpus={len(p.devices)} ngl={s['ngl']:<4} "
                      f"ts={str(s['ts']):<6} ot={len(s['ot'])} cache={s['moe_cache_mib']/1024:5.1f}G "
                      f"ctx={s['ctx']:<6} kv={s['ctk']:<5} t={s['threads']:<3} ~{p.est_tps:6.1f} tok/s")
    print(f"planning time: {time.time()-t0:.1f}s for {2*len(MODELS)*len(HW)} plans")
    for mn in ("moe-235b", "dense-70b", "moe-30b"):
        print(f"\nDetail: {mn} on 3090Ti+4090")
        print(plan(MODELS[mn], copy.deepcopy(HW["3090Ti+4090"]), PlanOptions(), caps_new).describe())
    print("ALL OK")
