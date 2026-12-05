// ================================================================== MTP draft head (qwen35moe "nextn" block)
// The model file carries one extra decoder block trained to predict further ahead. Semantics follow llama.cpp
// (src/models/qwen35moe.cpp graph_mtp, common/speculative.cpp draft-mtp):
//   x0 = eh_proj(concat(rms(emb(token)) * enorm, rms(h) * hnorm))        h = previous position's final hidden state
//   one full-attention block with its own KV cache + MoE, then shared_head_norm and the model's output head.
// Catch-up: for every position p the trunk processes, the block's K/V for (token_p, h_{p-1}) go into its cache.
// Draft: (pending token at pos0, trunk h at pos0-1) -> token for pos0+1 and the block's own h, which chains on.
// Experimental: enabled with SPW_MTP=1; measured by `spillway_engine.exe model --mtp K`.
__global__ void k_bf16_f32(const unsigned short* s, float* d, size_t n) {
    size_t i = blockIdx.x * (size_t)256 + threadIdx.x;
    if (i < n) d[i] = __uint_as_float((unsigned)s[i] << 16);
}
static const float* to_f32(Engine& e, const uint8_t* w, int ty, size_t n) {
    if (!w) return nullptr;
    if (ty == T_F32) return (const float*)w;
    if (ty != 30) return nullptr;                       // BF16
    float* d = nullptr;
    if (cudaMalloc(&d, n * 4) != cudaSuccess) return nullptr;
    k_bf16_f32<<<(unsigned)((n + 255) / 256), 256, 0, e.s>>>((const unsigned short*)w, d, n);
    return d;
}
// block 0: normalized token embedding -> cat[0..2048); block 1: normalized h -> cat[2048..4096); 32-wide sums to sx
__global__ void __launch_bounds__(256) k_mtp_cat(const uint8_t* E, int ty, const int* toks, const int* idx, const float* h,
                                                 const float* enw, const float* hnw, float* cat, float* sx, float eps) {
    __shared__ float red[8];
    int b = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    int tk = toks[idx ? *idx : 0];
    float v[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { int j = t * 8 + i; v[i] = b == 0 ? embed_val(E, ty, tk, j, 2048) : h[j]; ss += v[i] * v[i]; }
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    float sc = rsqrtf(tot / 2048.f + eps), s8 = 0.f;
    const float* nw = b == 0 ? enw : hnw;
#pragma unroll
    for (int i = 0; i < 8; ++i) { float y = v[i] * sc * nw[t * 8 + i]; cat[b * 2048 + t * 8 + i] = y; s8 += y; }
    s8 += __shfl_down_sync(0xffffffffu, s8, 1);
    s8 += __shfl_down_sync(0xffffffffu, s8, 2);
    if ((t & 3) == 0) sx[b * 64 + (t >> 2)] = s8;
}
// final hidden state of the position just computed: h = rms-normed x times the norm weight (8 blocks x 256)
__global__ void k_save_h(const float* u, const float* ssp, float eps, float* h) {
    int lane = threadIdx.x & 31, i = blockIdx.x * 256 + threadIdx.x;
    h[i] = u[i] * norm_scale(ssp, eps, lane);
}
// the drafted token becomes the next step's input; position and step advance
__global__ void k_mtp_next(const int* oi, const float* ov, int* tok, int* list, float* lv, int* step, int* pos) {
    if (threadIdx.x) return;
    int s = *step;
    tok[0] = oi[0]; list[s] = oi[0]; lv[s] = ov[0] - ov[1];     // confidence: top-1 minus top-2 logit
    *step = s + 1; *pos += 1;
}
static const int EXT_CAP = 32768;
// output head on a subset of the vocabulary: rows [0, nb) and ext[0 .. *nextp). One warp per row.
__global__ void __launch_bounds__(256) k_head_sub(const uint8_t* __restrict__ W, int ty, int nb, const int* ext, const int* nextp,
                                                  const float* __restrict__ x, const float* __restrict__ sx, const float* ssp,
                                                  float eps, float* out) {
    int lane = threadIdx.x & 31, nw = gridDim.x * 8, n = nb + *nextp;
    const float nsc = norm_scale(ssp, eps, lane);
    for (int r0 = blockIdx.x * 8 + (threadIdx.x >> 5); r0 < n; r0 += nw) {
        int row = r0 < nb ? r0 : ext[r0 - nb];
        float acc = row_dot<8>(W, ty, row, x, sx, lane) * nsc;
        if (lane == 0) out[r0] = acc;
    }
}
// top-1 (value, token) and the top-2 value of L[0 .. nb + *nextp); entries past nb map to tokens through ext.
__global__ void __launch_bounds__(1024) k_top2(const float* L, int nb, const int* nextp, const int* ext, float* outv, int* outi) {
    __shared__ float s1[32], s2[32];
    __shared__ int si[32];
    const int n = nb + (nextp ? *nextp : 0);
    float b1 = -INFINITY, b2 = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = L[i];
        if (v > b1 || (v == b1 && i < bi)) { b2 = b1; b1 = v; bi = i; } else if (v > b2) b2 = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float o1 = __shfl_xor_sync(0xffffffffu, b1, o), o2 = __shfl_xor_sync(0xffffffffu, b2, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (o1 > b1 || (o1 == b1 && oi < bi)) { b2 = fmaxf(b1, o2); b1 = o1; bi = oi; } else b2 = fmaxf(b2, o1);
    }
    if ((threadIdx.x & 31) == 0) { s1[threadIdx.x >> 5] = b1; s2[threadIdx.x >> 5] = b2; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) {
            if (s1[w] > b1 || (s1[w] == b1 && si[w] < bi)) { b2 = fmaxf(b1, s2[w]); b1 = s1[w]; bi = si[w]; } else b2 = fmaxf(b2, s1[w]);
        }
        outv[0] = b1; outv[1] = b2; outi[0] = bi < nb ? bi : ext[bi - nb];
    }
}
// x0 from (token, h) and its attn_norm in producer form (u2 / sxr / ssp)
static void mtp_input(Engine& e, const int* toks, const int* idx, const float* h) {
    k_mtp_cat<<<2, 256, 0, e.s>>>(e.embd, e.t_embd, toks, idx, h, e.m_enorm, e.m_hnorm, e.mcat, e.msx, e.eps);
    k_oproj2<<<64, 1024, 0, e.s>>>(e.eh_proj, e.t_eh, e.mcat, e.msx, e.mzero,
                                  Prod{e.mx, e.u2, e.sxr, e.ssp, e.gp, e.mtp.attn_norm, nullptr, nullptr});
}
// The block at position *pp. kv_only: just this position's K and V into the block's cache (catch-up).
static void mtp_block(Engine& e, const int* pp, bool kv_only) {
    const Layer& l = e.mtp;
    float* x = e.mx; float* y = e.my;
    MV m{};
    m.ssp = e.ssp; m.eps = e.eps;
    if (kv_only) {
        m.W[0] = l.k; m.ty[0] = l.t_k; m.rows[0] = 512; m.y[0] = e.kk;
        m.W[1] = l.v; m.ty[1] = l.t_v; m.rows[1] = 512; m.y[1] = e.vv;
        m.n = 2;
        k_mv<8><<<1024 / 8, 256, 0, e.s>>>(m, e.u2, e.sxr);
        k_dattn_prep<<<18, 256, 0, e.s>>>(e.big, e.kk, e.vv, l.qn, l.kn, l.Kc, l.Vc, e.qa, pp, e.theta_scale, e.eps);
        return;
    }
    m.W[0] = l.q; m.ty[0] = l.t_q; m.rows[0] = 8192; m.y[0] = e.big;
    m.W[1] = l.k; m.ty[1] = l.t_k; m.rows[1] = 512; m.y[1] = e.kk;
    m.W[2] = l.v; m.ty[2] = l.t_v; m.rows[2] = 512; m.y[2] = e.vv;
    m.n = 3;
    k_mv<8><<<(8192 + 1024) / 8, 256, 0, e.s>>>(m, e.u2, e.sxr);
    k_dattn_prep<<<18, 256, 0, e.s>>>(e.big, e.kk, e.vv, l.qn, l.kn, l.Kc, l.Vc, e.qa, pp, e.theta_scale, e.eps);
    k_dattn_split<<<dim3(std::min(128, (e.ctx + DCH - 1) / DCH), 2), 256, 0, e.s>>>(e.qa, l.Kc, l.Vc, pp, e.dOp, e.dMp, e.dLp);
    k_dattn_combine<<<16, 256, 0, e.s>>>(e.dOp, e.dMp, e.dLp, e.big, pp, e.v2, e.sx2);
    k_oproj2<<<64, 1024, 0, e.s>>>(l.o, l.t_o, e.v2, e.sx2, x, Prod{y, e.u2, e.sxr, e.ssp, e.gp, l.post_norm, l.gsh, nullptr});
    std::swap(x, y);
    k_router2<<<dim3(e.nexp / 8, 4), 256, 0, e.s>>>(l.router, e.u2, e.part);
    k_gate_up2<<<bal_grid(e, 9 * e.nff, e.occ_gu), 256, 0, e.s>>>(l.wg, l.wu, l.wgs, l.wus, e.u2, e.sxr, e.part, e.ssp, e.gp,
                                                                 e.eps, l.t_gs, e.sel, e.wts, e.hb);
    Prod pd{y, e.u2, e.sxr, e.ssp, e.gp, e.m_shnorm, nullptr, nullptr};
    if (l.t_wd == T_Q6K) k_down2<T_Q6K><<<64, 1024, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, x, l.t_ds, pd);
    else k_down2<T_Q4K><<<64, 1024, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, x, l.t_ds, pd);
}
// called at the start of a trunk token step (inside the per-token graph): toks[*pos] with the previous position's h
static void mtp_catchup(Engine& e) {
    mtp_input(e, e.toks, e.pos, e.mh);
    mtp_block(e, e.pos, true);
}
// final hidden state of each chunk position: Hn[t] = rms(X[t]) * out_norm
__global__ void __launch_bounds__(256) k_pf_hn(const float* X, const float* nw, float* Hn, float eps) {
    __shared__ float red[8];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const float* x = X + (size_t)t * 2048 + tid * 8;
    float v[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = x[i]; ss += v[i] * v[i]; }
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    float sc = rsqrtf(tot / 2048.f + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) Hn[(size_t)t * 2048 + tid * 8 + i] = v[i] * sc * nw[tid * 8 + i];
}
// grid (T, 2): the MTP block's input for chunk token t, fp16: [rms(emb) * enorm | rms(h of the previous position) * hnorm]
__global__ void __launch_bounds__(256) k_pf_mtp_cat(const uint8_t* E, int ty, const int* toks, int p0, const int* pp, const float* Hn,
                                                    const float* mh, const float* enw, const float* hnw, __half* H16, float eps) {
    __shared__ float red[8];
    if (pp) p0 = *pp;
    int t = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int tk = toks[p0 + t];
    const float* h = t == 0 ? mh : Hn + (size_t)(t - 1) * 2048;
    float v[8], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { int j = tid * 8 + i; v[i] = b == 0 ? embed_val(E, ty, tk, j, 2048) : h[j]; ss += v[i] * v[i]; }
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    float sc = rsqrtf(tot / 2048.f + eps);
    const float* nw = b == 0 ? enw : hnw;
#pragma unroll
    for (int i = 0; i < 8; ++i) H16[(size_t)t * 4096 + b * 2048 + tid * 8 + i] = __float2half(v[i] * sc * nw[tid * 8 + i]);
}
// Catch-up for a chunk (batched prefill and bursts): K/V of every chunk position into the MTP block's cache, and the
// new pending h. In burst mode the live pending h is left alone; burst_commit takes it from bHn.
static void pf_mtp(Engine& e, PF& p, int p0, int T, const int* pp) {
    cudaStream_t s = e.s;
    const Layer& l = e.mtp;
    float* Hn = p.bm ? p.bHn : p.SD;
    k_pf_hn<<<T, 256, 0, s>>>(p.X, e.out_norm, Hn, e.eps);
    k_pf_mtp_cat<<<dim3(T, 2), 256, 0, s>>>(e.embd, e.t_embd, e.toks, p0, pp, Hn, e.mh, e.m_enorm, e.m_hnorm, p.H16, e.eps);
    gemm(s, e.eh_proj, e.t_eh, 16, 2048, p.H16, T, p.Y, 2048);
    k_pf_norm<<<T, 256, 0, s>>>(p.Y, l.attn_norm, nullptr, p.XH, nullptr, e.eps);
    gemm(s, l.k, l.t_k, 8, 512, p.XH, T, p.KB, 512);
    gemm(s, l.v, l.t_v, 8, 512, p.XH, T, p.VB, 512);
    k_pf_attn_prep<<<dim3(T, 18), 256, 0, s>>>(p.QKV, p.KB, p.VB, l.qn, l.kn, l.Kc, l.Vc, p.QR, p0, e.theta_scale, e.eps, pp);
    if (!p.bm) cudaMemcpyAsync(e.mh, Hn + (size_t)(T - 1) * 2048, 2048 * 4, cudaMemcpyDeviceToDevice, s);
}
static const int BURST_MAX_K = 16;
static bool mtp_load(Engine& e, int il) {
    Layer& l = e.mtp;
    std::string p = "blk." + std::to_string(il) + ".";
    int ty = 0, tg = 0, tu = 0, tgs = 0, tus = 0, tds = 0, tr = 0, tsg = 0;
    l.recr = false;
    l.attn_norm = (const float*)W(e, p + "attn_norm.weight"); l.post_norm = (const float*)W(e, p + "post_attention_norm.weight");
    l.q = W(e, p + "attn_q.weight", &l.t_q); l.k = W(e, p + "attn_k.weight", &l.t_k);
    l.v = W(e, p + "attn_v.weight", &l.t_v); l.o = W(e, p + "attn_output.weight", &l.t_o);
    l.qn = (const float*)W(e, p + "attn_q_norm.weight"); l.kn = (const float*)W(e, p + "attn_k_norm.weight");
    e.eh_proj = W(e, p + "nextn.eh_proj.weight", &e.t_eh);
    e.m_enorm = (const float*)W(e, p + "nextn.enorm.weight"); e.m_hnorm = (const float*)W(e, p + "nextn.hnorm.weight");
    e.m_shnorm = (const float*)W(e, p + "nextn.shared_head_norm.weight", &ty, false);
    if (!e.m_shnorm) e.m_shnorm = e.out_norm;
    const uint8_t* rr = W(e, p + "ffn_gate_inp.weight", &tr);
    const uint8_t* sg = W(e, p + "ffn_gate_inp_shexp.weight", &tsg);
    l.wg = W(e, p + "ffn_gate_exps.weight", &tg); l.wu = W(e, p + "ffn_up_exps.weight", &tu);
    l.wd = W(e, p + "ffn_down_exps.weight", &l.t_wd);
    l.wgs = W(e, p + "ffn_gate_shexp.weight", &tgs); l.wus = W(e, p + "ffn_up_shexp.weight", &tus);
    l.wds = W(e, p + "ffn_down_shexp.weight", &tds);
    if (!l.attn_norm || !l.post_norm || !l.q || !l.k || !l.v || !l.o || !l.qn || !l.kn || !e.eh_proj || !e.m_enorm || !e.m_hnorm ||
        !rr || !sg || !l.wg || !l.wu || !l.wd || !l.wgs || !l.wus || !l.wds) return false;
    if (W(e, p + "nextn.embed_tokens.weight", &ty, false) || W(e, p + "nextn.shared_head_head.weight", &ty, false))
        FAIL("MTP block with its own embedding or head is not supported yet");
    if (!q8r(e, l.q, &l.t_q, 2048, 8192) || !q8r(e, l.k, &l.t_k, 2048, 512) || !q8r(e, l.v, &l.t_v, 2048, 512) ||
        !q8r(e, l.o, &l.t_o, 4096, 2048) || !q8r(e, e.eh_proj, &e.t_eh, 4096, 2048) ||
        !q8r(e, l.wgs, &tgs, 2048, 512) || !q8r(e, l.wus, &tus, 2048, 512) || !q8r(e, l.wds, &tds, 512, 2048)) return false;
    for (int t : {l.t_q, l.t_k, l.t_v, l.t_o, e.t_eh}) if (t != T_Q4K && t != T_Q6K && t != T_Q8R) FAIL("MTP block: tensor type %d not supported", t);
    if (tg != T_Q4K || tu != T_Q4K || tgs != tus || (tgs != T_Q4K && tgs != T_Q8R)) FAIL("MTP block: expert gate/up types unsupported");
    if ((l.t_wd != T_Q4K && l.t_wd != T_Q6K) || (tds != l.t_wd && tds != T_Q8R)) FAIL("MTP block: expert down types unsupported");
    l.t_gs = tgs; l.t_ds = tds;
    l.router = to_f32(e, rr, tr, (size_t)256 * 2048); l.gsh = to_f32(e, sg, tsg, 2048);
    if (!l.router || !l.gsh) FAIL("MTP block: router type not supported (%d, %d)", tr, tsg);
    CKB(cudaMalloc(&l.Kc, (size_t)e.ctx * 512 * 2)); CKB(cudaMalloc(&l.Vc, (size_t)e.ctx * 512 * 2));
    auto fz = [&](float** q, size_t n) -> bool { CKB(cudaMalloc(q, n * 4)); CKB(cudaMemset(*q, 0, n * 4)); return true; };
    if (!fz(&e.mh, 2048) || !fz(&e.mdh, 2048) || !fz(&e.mcat, 4096) || !fz(&e.msx, 128) || !fz(&e.mzero, 2048) || !fz(&e.mx, 2048) ||
        !fz(&e.my, 2048) || !fz(&e.mov, TOPK) || !fz(&e.mlv, 64)) return false;
    CKB(cudaMalloc(&e.mtok, 16)); CKB(cudaMalloc(&e.mpos, 16)); CKB(cudaMalloc(&e.mstep, 16)); CKB(cudaMalloc(&e.mlist, 64 * 4));
    CKB(cudaMalloc(&e.moi, TOPK * 4));
    e.has_mtp = true; e.mtp_on = 1;
    if (getenv("SPW_MTP_K")) e.mtp_kmax = std::max(1, std::min(BURST_MAX_K, atoi(getenv("SPW_MTP_K"))));
    if (getenv("SPW_MTP_KMIN")) e.mtp_kmin = std::max(1, atoi(getenv("SPW_MTP_KMIN")));
    if (getenv("SPW_MTP_MARGIN")) e.mtp_margin = (float)atof(getenv("SPW_MTP_MARGIN"));
    if (getenv("SPW_MTP_BASE")) e.mtp_base = atoi(getenv("SPW_MTP_BASE"));
    if (getenv("SPW_MTP_CMIN")) e.mtp_cmin = (float)atof(getenv("SPW_MTP_CMIN"));
    if (getenv("SPW_MTP_GAIN")) e.mtp_gain = (float)atof(getenv("SPW_MTP_GAIN"));
    if (e.mtp_base <= 0 || e.mtp_base >= e.n_vocab) e.mtp_base = 0;
    CKB(cudaMalloc(&e.mext, EXT_CAP * 4)); CKB(cudaMalloc(&e.mnext, 16)); CKB(cudaMemset(e.mnext, 0, 16));
    e.mseen.assign(e.n_vocab, 0); e.h_ext.assign(EXT_CAP, 0);
    return true;
}
