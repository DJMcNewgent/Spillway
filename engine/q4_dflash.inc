// qwen4exp engine: the DFlash2 drafter (dflash-Qwen3.8-Flash-Next-Q8_0.gguf), ported from llama.cpp's models/dflash.cpp,
// dflash2.cpp and common/speculative.cpp.
//   inject: for every token the main model has run, five of its layer inputs (layers 6, 16, 26, 36, 46; mean of the 4
//           residual streams) are fused (fc, RMS norm) and turned into keys and values of the drafter's 5 layers.
//   block:  [pending token, 7 x MASK] at the next positions goes through the 5 layers once (non causal attention over the
//           injected cache and the block itself, dynamic convolutions over the block), then the main model's output head.
//   walk:   top 16 candidates per position; score = logit + successor[cand] . (predecessor[previous token] * gate);
//           greedy walk on the host, stopping when the best candidate's probability falls under p_min.
// The drafter lives on the GPU that holds the head. Drafts are verified by the main model, so output never changes.

// ---------------------------------------------------------------- kernels
// keys of an injected token: per head RMS norm x weight, RoPE (pairs i, i + 64, angle pos * 10000^(-i/64)); values as they are
__global__ void __launch_bounds__(128) k_df_kv(const float* kb, const float* vb, const float* kn, float* Kc, float* Vc, const int* ctl, const int* gd) { if (gd[2]) return; TOK(kb); TOK(vb);
    __shared__ float xs[128], red[8];
    const int hd = blockIdx.x, d = threadIdx.x, pos = ctl[0] + blockIdx.y;
    float x = kb[hd * 128 + d];
    x = x * rsqrtf(block_sum(x * x, red) / 128.f + EPS) * kn[d];
    xs[d] = x;
    __syncthreads();
    float sn, cs;
    if (gd[3]) {                                             // adjacent pairs (2i, 2i + 1)
        const int i = d >> 1;
        sincosf((float)pos * powf(10000.f, -(float)i / 64.f), &sn, &cs);
        x = (d & 1) ? xs[d - 1] * sn + xs[d] * cs : xs[d] * cs - xs[d + 1] * sn;
    } else {                                                 // pairs (i, i + 64)
        const int i = d & 63;
        sincosf((float)pos * powf(10000.f, -(float)i / 64.f), &sn, &cs);
        x = d < 64 ? xs[i] * cs - xs[i + 64] * sn : xs[i] * sn + xs[i + 64] * cs;
    }
    const size_t o = ((size_t)pos * 8 + hd) * 128 + d;
    Kc[o] = x; Vc[o] = vb[hd * 128 + d];
}
// block positions: blocks 0..31 = query heads, 32..39 = key heads: RMS norm x weight, RoPE
__global__ void __launch_bounds__(128) k_df_qk(const float* q, const float* k, const float* qn, const float* kn, float* Qb, float* Kb, const int* ctl, const int* gd) { if (gd[2]) return; TOK(q); TOK(k); TOK(Qb); TOK(Kb);
    __shared__ float xs[128], red[8];
    const int b = blockIdx.x, d = threadIdx.x, pos = ctl[0] + blockIdx.y;
    float x = b < 32 ? q[b * 128 + d] : k[(b - 32) * 128 + d];
    x = x * rsqrtf(block_sum(x * x, red) / 128.f + EPS) * (b < 32 ? qn[d] : kn[d]);
    xs[d] = x;
    __syncthreads();
    float sn, cs;
    if (gd[3]) {                                             // adjacent pairs (2i, 2i + 1)
        const int i = d >> 1;
        sincosf((float)pos * powf(10000.f, -(float)i / 64.f), &sn, &cs);
        x = (d & 1) ? xs[d - 1] * sn + xs[d] * cs : xs[d] * cs - xs[d + 1] * sn;
    } else {                                                 // pairs (i, i + 64)
        const int i = d & 63;
        sincosf((float)pos * powf(10000.f, -(float)i / 64.f), &sn, &cs);
        x = d < 64 ? xs[i] * cs - xs[i + 64] * sn : xs[i] * sn + xs[i + 64] * cs;
    }
    if (b < 32) Qb[b * 128 + d] = x; else Kb[(b - 32) * 128 + d] = x;
}
// one block position (grid row) attends over the cache [0, n) and all T block positions; head h uses key head h / 4
__global__ void __launch_bounds__(128) k_df_attn(const float* Qb, const float* Kc, const float* Vc, const float* Kb, const float* Vb, const int* ctl, float* out, int T, const int* gd) { if (gd[2]) return; TOK(Qb); TOK(out);
    __shared__ float sc[CTX + Q4_TB], q[128], red[8];
    const int h = blockIdx.x, g = h >> 2, d = threadIdx.x, n = ctl[0], tot = n + T;
    q[d] = Qb[h * 128 + d];
    __syncthreads();
    float m = -1e30f;
    for (int t = d; t < tot; t += 128) {
        const float* k = t < n ? Kc + ((size_t)t * 8 + g) * 128 : Q4_XT(Kb, t - n) + g * 128;
        float a = 0.f;
        for (int j = 0; j < 128; ++j) a += k[j] * q[j];
        sc[t] = a * 0.08838834764831845f;
        m = fmaxf(m, sc[t]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((d & 31) == 0) red[d >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float a = 0.f;
    for (int t = d; t < tot; t += 128) { sc[t] = expf(sc[t] - m); a += sc[t]; }
    const float sum = block_sum(a, red);
    float o = 0.f;
    for (int t = 0; t < tot; ++t) o += sc[t] * (t < n ? Vc[((size_t)t * 8 + g) * 128 + d] : Q4_XT(Vb, t - n)[g * 128 + d]);
    out[h * 128 + d] = o / sum;
}
// dynamic convolution over the block: out_t[c] = sum over taps (dyn_t[c / 16][tap][side] + base[c][tap][side]) * in_(t - tap)[c]
__global__ void k_df_conv(const float* in, const float* dyn, const float* base, float* out, int side, int T, const int* gd) { if (gd[2]) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= E) return;
    const int g = c >> 4;
    const float b0 = base[c + E * (2 * side)], b1 = base[c + E * (1 + 2 * side)];
    float prev = 0.f;
    for (int t = 0; t < T; ++t) {
        const float xv = Q4_XT(in, t)[c];
        const float* dt = Q4_XT(dyn, t);
        float o = (dt[g + 160 * (2 * side)] + b0) * xv;
        if (t > 0) o += (dt[g + 160 * (1 + 2 * side)] + b1) * prev;
        Q4_YT(out, t)[c] = o;
        prev = xv;
    }
}
__global__ void k_df_add(const float* a, const float* b, float* out, const int* gd) { if (gd[2]) return; TOK(a); TOK(b); TOK(out);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < E) out[i] = a[i] + b[i];
}
// the 16 largest logits of a position, descending (ties to the lower id)
__global__ void __launch_bounds__(1024) k_top16(const float* v, int n, float* tv, int* ti, const int* gd) { if (gd[2]) return; TOK(v); TOK(tv); TOK(ti);
    __shared__ float wv[32], pv;
    __shared__ int wi[32], pi;
    float lastv = INFINITY; int lasti = -1;
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += 1024) {
            const float x = v[i];
            if ((x < lastv || (x == lastv && i > lasti)) && x > bv) { bv = x; bi = i; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float cv = __shfl_xor_sync(0xffffffffu, bv, o); const int ci = __shfl_xor_sync(0xffffffffu, bi, o);
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
        }
        if ((threadIdx.x & 31) == 0) { wv[threadIdx.x >> 5] = bv; wi[threadIdx.x >> 5] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < 32; ++w) if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) { bv = wv[w]; bi = wi[w]; }
            pv = bv; pi = bi; tv[r] = bv; ti[r] = bi;
        }
        __syncthreads();
        lastv = pv; lasti = pi;
    }
}

// ---------------------------------------------------------------- host
static const int DF_NL = 5, DF_ROW = 16 + 16 + 256;                         // per position to the host: 16 ids, 16 logits, 256 gate values
struct DF {
    bool on = false;
    Q4* m = nullptr;                                                        // the GPU instance that holds the head
    std::map<std::string, Ten> T;
    float *Kc[DF_NL], *Vc[DF_NL];
    float *g0, *g, *kb, *vb, *x, *n, *dyn, *n2, *q, *Qb, *Kb, *att, *o, *o2, *h, *f1, *ff, *fo, *e, *sg, *tv;
    int* ti; uint8_t* erow;
    cudaGraphExec_t g_inj[Q4_TB + 1], g_blk;
    bool inj_built[Q4_TB + 1] = {};
    float* h_out = nullptr;                                                 // pinned, Q4_TB x DF_ROW
    const uint8_t *sel_prev = nullptr, *sel_next = nullptr;                 // Q8_0 rows of 256, on the host
    float pmin = 0.5f, cmin = 0.45f;                                         // per draft and whole chain confidence floors
    int bt = 5;                                                             // block tokens: the pending token + drafts per call
    long long calls = 0, drafted = 0, accepted = 0, hk[8] = {}, ha[8] = {}, first_ok = 0; double ms_draft = 0, ms_pass = 0;
    Ten& t(const std::string& n) { auto it = T.find(n); if (it == T.end()) { printf("missing drafter tensor %s\n", n.c_str()); exit(1); } return it->second; }
    const float* w(const std::string& n) { return (const float*)t(n).dev; }
};
static DF g_df;
static const int MASK_TOKEN = 248077;

static bool df_load(Q4& m, const char* manifest) {
    DF& df = g_df;
    FILE* f = fopen(manifest, "r");
    if (!f) { printf("cannot read %s (run: py tools\\q4_dflash_manifest.py)\n", manifest); return false; }
    char line[2048], name[512];
    const uint8_t* map = nullptr;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == 'F') { char* p = line + 2; strtol(p, &p, 10); while (*p == ' ') ++p; p[strcspn(p, "\r\n")] = 0; map = map_file(p); }
        else if (line[0] == 'T') {
            Ten t;
            sscanf(line + 2, "%511s %d %d %lld %lld %lld %d %llu %llu", name, &t.ty, &t.nd, &t.d[0], &t.d[1], &t.d[2], &t.file, &t.off, &t.bytes);
            df.T[name] = t;
        }
    }
    fclose(f);
    CK(cudaSetDevice(m.device));
    size_t bytes = 0;
    for (auto& kv : df.T) {
        Ten& t = kv.second;
        t.host = map + t.off;
        if (kv.first.find("selector_predecessor") != std::string::npos || kv.first.find("selector_successor") != std::string::npos) continue;
        CK(cudaMalloc(&t.dev, t.bytes));
        CK(cudaMemcpy(t.dev, t.host, t.bytes, cudaMemcpyHostToDevice));
        bytes += t.bytes;
        if (t.ty == Q4T_Q8 && t.d[0] % 32 == 0 && t.d[0] <= 12800) {
            k_q8_to_q8r<<<(unsigned)(t.nd > 1 ? t.d[1] : 1), 256, 0, m.s>>>(t.dev, (int)t.d[0]);
            t.ty = Q4T_Q8R;
        }
    }
    df.sel_prev = df.t("selector_predecessor.weight").host; df.sel_next = df.t("selector_successor.weight").host;
    for (int l = 0; l < DF_NL; ++l) { fbuf(&df.Kc[l], (size_t)CTX * 1024); fbuf(&df.Vc[l], (size_t)CTX * 1024); }
    abuf(m, &df.g0, E); abuf(m, &df.g, E); abuf(m, &df.kb, 1024); abuf(m, &df.vb, 1024); abuf(m, &df.x, E); abuf(m, &df.n, E); abuf(m, &df.dyn, 640);
    abuf(m, &df.n2, E); abuf(m, &df.q, 4096); abuf(m, &df.Qb, 4096); abuf(m, &df.Kb, 1024); abuf(m, &df.att, 4096); abuf(m, &df.o, E); abuf(m, &df.o2, E);
    abuf(m, &df.h, E); abuf(m, &df.f1, 2 * 7680); abuf(m, &df.ff, 7680); abuf(m, &df.fo, E); abuf(m, &df.e, E); abuf(m, &df.sg, 256); abuf(m, &df.tv, 16);
    abuf(m, (float**)&df.ti, 16); abuf(m, (float**)&df.erow, 680);
    CK(cudaMallocHost(&df.h_out, Q4_TB * DF_ROW * 4));
    const uint8_t* emb = m.t("token_embd.weight").host;                    // MASK rows stay in arenas 1..7 for good
    for (int t = 1; t < Q4_TB; ++t) CK(cudaMemcpy(df.erow + (size_t)t * Q4_ARENA, emb + (size_t)MASK_TOKEN * 2720, 2720, cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(m.s));
    const char* pm = getenv("SPW_Q4_PMIN");
    if (pm && *pm) df.pmin = (float)atof(pm);
    { const char* v = getenv("SPW_Q4_CMIN"); if (v && *v) df.cmin = (float)atof(v); }
    { const char* v = getenv("SPW_Q4_DRAFT_N"); if (v && *v) df.bt = std::max(2, std::min(Q4_TB, atoi(v) + 1)); }
    df.m = &m; df.on = true;
    printf("drafter: %zu tensors, %.2f GiB on device %d, %d drafts per call, p_min %.2f, chain floor %.2f\n", df.T.size(), bytes / 1073741824.0, m.device, df.bt - 1, df.pmin, df.cmin);
    return true;
}
// keys and values of the tokens of the pass that just ran (their taps are in m.tap), at positions ctl[0] + t
static void df_inject_ops(Q4& m) {
    DF& df = g_df;
    mv(m, df.t("fc.weight"), m.tap, df.g0);
    k_hc_norm<<<dim3(1, m.nt), 1024, 0, m.s>>>(df.g0, df.w("enc.output_norm.weight"), df.g, m.ctl);
    for (int l = 0; l < DF_NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        mv(m, df.t(b + "attn_k.weight"), df.g, df.kb);
        mv(m, df.t(b + "attn_v.weight"), df.g, df.vb);
        k_df_kv<<<dim3(8, m.nt), 128, 0, m.s>>>(df.kb, df.vb, df.w(b + "attn_k_norm.weight"), df.Kc[l], df.Vc[l], m.ctl, m.ctl);
    }
}
static void df_inject(Q4& m, int T, bool immediate) {
    DF& df = g_df;
    if (immediate) { df_inject_ops(m); return; }
    if (!df.inj_built[T]) {
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(m.s, cudaStreamCaptureModeGlobal));
        df_inject_ops(m);
        CK(cudaStreamEndCapture(m.s, &gr));
        CK(cudaGraphInstantiate(&df.g_inj[T], gr, 0));
        CK(cudaGraphDestroy(gr));
        df.inj_built[T] = true;
    }
    CK(cudaGraphLaunch(df.g_inj[T], m.s));
}
// the block [pending token, MASK x 7] through the 5 layers, the main head, the selector gate and the top 16 per position
static void df_block_ops(Q4& m) {
    DF& df = g_df;
    const int T = df.bt;
    k_embed_q8<<<dim3(E / 256, T), 256, 0, m.s>>>(df.erow, df.x, m.ctl);
    for (int l = 0; l < DF_NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        k_hc_norm<<<dim3(1, T), 1024, 0, m.s>>>(df.x, df.w(b + "attn_norm.weight"), df.n, m.ctl);
        mv(m, df.t(b + "attn_conv_proj.weight"), df.n, df.dyn);
        k_df_conv<<<E / 256, 256, 0, m.s>>>(df.n, df.dyn, df.w(b + "attn_conv_base"), df.n2, 0, T, m.ctl);
        mv(m, df.t(b + "attn_q.weight"), df.n2, df.q);
        mv(m, df.t(b + "attn_k.weight"), df.n2, df.kb);
        mv(m, df.t(b + "attn_v.weight"), df.n2, df.vb);
        k_df_qk<<<dim3(40, T), 128, 0, m.s>>>(df.q, df.kb, df.w(b + "attn_q_norm.weight"), df.w(b + "attn_k_norm.weight"), df.Qb, df.Kb, m.ctl, m.ctl);
        k_df_attn<<<dim3(32, T), 128, 0, m.s>>>(df.Qb, df.Kc[l], df.Vc[l], df.Kb, df.vb, m.ctl, df.att, T, m.ctl);
        mv(m, df.t(b + "attn_output.weight"), df.att, df.o);
        k_df_conv<<<E / 256, 256, 0, m.s>>>(df.o, df.dyn, df.w(b + "attn_conv_base"), df.o2, 1, T, m.ctl);
        k_df_add<<<dim3(E / 256, T), 256, 0, m.s>>>(df.o2, df.x, df.h, m.ctl);
        k_hc_norm<<<dim3(1, T), 1024, 0, m.s>>>(df.h, df.w(b + "ffn_norm.weight"), df.n, m.ctl);
        mv(m, df.t(b + "ffn_conv_proj.weight"), df.n, df.dyn);
        k_df_conv<<<E / 256, 256, 0, m.s>>>(df.n, df.dyn, df.w(b + "ffn_conv_base"), df.n2, 0, T, m.ctl);
        mv(m, df.t(b + "ffn_gate.weight"), df.n2, df.f1);
        mv(m, df.t(b + "ffn_up.weight"), df.n2, df.f1 + 7680);
        k_silu_mul<<<dim3(7680 / 256, T), 256, 0, m.s>>>(df.f1, df.f1 + 7680, df.ff, 7680, m.ctl);
        mv(m, df.t(b + "ffn_down.weight"), df.ff, df.fo);
        k_df_conv<<<E / 256, 256, 0, m.s>>>(df.fo, df.dyn, df.w(b + "ffn_conv_base"), df.o2, 1, T, m.ctl);
        k_df_add<<<dim3(E / 256, T), 256, 0, m.s>>>(df.o2, df.h, df.x, m.ctl);
    }
    k_hc_norm<<<dim3(1, T), 1024, 0, m.s>>>(df.x, df.w("output_norm.weight"), df.e, m.ctl);
    mv(m, m.t("output.weight"), df.e, m.logits);
    mv(m, df.t("selector_hidden.weight"), df.e, df.sg);
    k_top16<<<dim3(1, T), 1024, 0, m.s>>>(m.logits, NVOC, df.tv, df.ti, m.ctl);
    for (int t = 1; t < T; ++t) {
        float* h = df.h_out + t * DF_ROW;
        CK(cudaMemcpyAsync(h, (char*)df.ti + (size_t)t * Q4_ARENA, 64, cudaMemcpyDeviceToHost, m.s));
        CK(cudaMemcpyAsync(h + 16, Q4_XT(df.tv, t), 64, cudaMemcpyDeviceToHost, m.s));
        CK(cudaMemcpyAsync(h + 32, Q4_XT(df.sg, t), 1024, cudaMemcpyDeviceToHost, m.s));
    }
}
static void df_build(Q4& m) {
    const int keep = m.nt;
    m.nt = g_df.bt;
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(m.s, cudaStreamCaptureModeGlobal));
    df_block_ops(m);
    CK(cudaStreamEndCapture(m.s, &gr));
    CK(cudaGraphInstantiate(&g_df.g_blk, gr, 0));
    CK(cudaGraphDestroy(gr));
    m.nt = keep;
}
static inline float df_half(const uint8_t* p) {
    const uint32_t h = p[0] | (p[1] << 8), s = h >> 15, e = (h >> 10) & 31, f = h & 1023;
    float v = e == 0 ? ldexpf((float)f, -24) : e == 31 ? INFINITY : ldexpf((float)(f | 1024), (int)e - 25);
    return s ? -v : v;
}
static void df_sel_row(const uint8_t* tab, int tok, float* out) {            // one Q8_0 row of 256
    const uint8_t* r = tab + (size_t)tok * 272;
    for (int b = 0; b < 8; ++b) {
        const float d = df_half(r + b * 34);
        const int8_t* q = (const int8_t*)(r + b * 34 + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)q[j];
    }
}
// drafts for the tokens after `anchor` (picked, not yet run); returns how many (0..7)
static int df_draft(std::vector<Q4*>& M, int anchor, int* d) {
    DF& df = g_df;
    Q4& m = *df.m;
    const int n = (int)M[0]->toks.size();
    if (!df.on || n + Q4_TB > CTX) return 0;
    m.nt = df.bt;
    const auto t0 = std::chrono::steady_clock::now();
    CK(cudaSetDevice(m.device));
    CK(cudaMemcpy(df.erow, m.t("token_embd.weight").host + (size_t)anchor * 2720, 2720, cudaMemcpyHostToDevice));
    const int c8[8] = {n, df.bt, 0, g_rope_var, 0, 0, m.par, m.kprev};
    CK(cudaMemcpy(m.ctl, c8, 32, cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(df.g_blk, m.s));
    CK(cudaStreamSynchronize(m.s));
    ++df.calls;
    int prev = anchor, k = 0;
    float pr[256], su[256], w[256], s[16], cum = 1.f;
    for (int i = 1; i < df.bt; ++i) {
        const float* h = df.h_out + i * DF_ROW;
        const int* ids = (const int*)h; const float *vals = h + 16, *gate = h + 32;
        df_sel_row(df.sel_prev, prev, pr);
        for (int r = 0; r < 256; ++r) w[r] = pr[r] * gate[r];
        int bj = 0;
        for (int j = 0; j < 16; ++j) {
            df_sel_row(df.sel_next, ids[j], su);
            float a = vals[j];
            for (int r = 0; r < 256; ++r) a += su[r] * w[r];
            s[j] = a;
            if (a > s[bj]) bj = j;
        }
        float sum = 0.f;
        for (int j = 0; j < 16; ++j) sum += expf(s[j] - s[bj]);
        cum *= 1.f / sum;
        if (1.f / sum < df.pmin || cum < df.cmin) break;
        d[k++] = ids[bj]; prev = ids[bj];
    }
    df.ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return k;
}
