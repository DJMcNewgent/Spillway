// qwen4exp engine (Qwen3.8 Flash Next), step 1: a correct per-token forward pass on one GPU.
// Dense weights live on the GPU as the raw GGUF bytes; experts are copied from the mapped file into a slot cache on
// first use; the PLE hash table stays on disk (16 rows of 90 bytes per token). Dense attention, context up to 2,048.
// Spec: project docs milestone 10 and 11; reference: tools/q4_ref.py. Speed work comes after this matches.
// build: engine\q4_build.bat   run: q4_engine.exe <manifest> --ids 1,2,3 [--gen N] [--dump file] [--slots N] [--device D]
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "q4_kernels.inc"

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { printf("CUDA error: %s (line %d)\n", cudaGetErrorString(_e), __LINE__); exit(1); } } while (0)
static const int E = 2560, HC = 4, HD = HC * E, NL = 48, NEXP = 512, TOPE = 10, FF = 640, CTX = 2048, NVOC = 248320;
static const size_t GU_MAX = 640ull * 1100, DN_BYTES = 2560ull * 360, RAW = 2 * GU_MAX + DN_BYTES;   // raw GGUF bytes of one expert
static const size_t N4_MAT = 1024000, SLOT = 3 * N4_MAT;                                            // gate, up, down as N4
#define EPS 1e-6f
#define TOK(p) p = (decltype(p))((const char*)(p) + (size_t)blockIdx.y * Q4_ARENA)   // this block's token
static bool g_fill_sync = false;
static long long g_uniq = 0, g_picks = 0, g_uniq_by[Q4_TB + 1] = {}, g_picks_by[Q4_TB + 1] = {};   // distinct experts and picks in multi token passes
static int g_rope_var = 0;                                 // drafter RoPE layout (diagnostic)
static bool g_peek = false;
static bool g_exit = false;
static long long ex_n = 0, ex_ok[8], ex_same[8];             // early exit guesses that match the final token / the previous exit
static const int PEEK_P[4] = {10, 16, 24, 32};
static long long pk_all = 0, pk_miss = 0, pk_hit_all[2][4], pk_hit_miss[2][4];
static std::vector<float> pk_pred[2][48];                 // [lookahead - 1][layer]: predicted router logits
static double g_t_ple = 0;                                  // ms spent fetching PLE rows on the host
static const int SVN = 8288;                                // per token saved delta net inputs: 16 k heads, 48 v heads, 48 decays, 48 betas
static const int AHEAD = 2;                                  // segments queued in front of the GPU
static const int CTLN = 16 + NL * Q4_TB * 2 * TOPE;             // ints in the control block

// ---------------------------------------------------------------- small kernels
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigm(x); }
__device__ float block_sum(float a, float* red) {            // any block of whole warps, up to 8
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}
__global__ void k_embed_q8(const uint8_t* row, float* x, const int* gd) { if (gd[2]) return; TOK(row); TOK(x);    // one Q8_0 row of the token embedding
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    const uint8_t* b = row + (size_t)(i >> 5) * 34;
    x[i] = q4_half(b) * (float)((const int8_t*)b)[2 + (i & 31)];
}
__global__ void k_tile(const float* x, float* res, const int* gd) { if (gd[2]) return; TOK(x); TOK(res);
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < HD) res[i] = x[i % E];
}
// grouped RMS norm: one block per stream, y = x / rms(x) * w
__global__ void k_hc_norm(const float* x, const float* w, float* y, const int* gd) { if (gd[2]) return; TOK(x); TOK(y);
    __shared__ float red[32];
    const float* xc = x + blockIdx.x * E;
    float a = 0.f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) a += xc[i] * xc[i];
    float sc = rsqrtf(block_sum(a, red) / E + EPS);
    for (int i = threadIdx.x; i < E; i += blockDim.x) y[blockIdx.x * E + i] = xc[i] * sc * w[blockIdx.x * E + i];
}
__global__ void k_scale_silu(float* v, int n, float s, const int* gd) { if (gd[2]) return; TOK(v);
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) v[i] = silu(v[i] * s);
}
__global__ void k_hc_mixed(const float* xn, const float* gate, float* mixed, const int* gd) { if (gd[2]) return; TOK(xn); TOK(gate); TOK(mixed);
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    float a = 0.f;
    for (int c = 0; c < HC; ++c) a += xn[c * E + i] * sigm(gate[c * E + i]);
    mixed[i] = a * (1.f / HC);
}
__global__ void k_hc_combine(float* res, const float* out, const float* inj, const int* gd) { if (gd[2]) return; TOK(res); TOK(out); TOK(inj);
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < HD) res[i] += out[i % E] * 2.f * sigm(inj[i / E] * (1.f / HC));
}
// delta net inputs: eg = exp(softplus(alpha + dt) * a), bt = sigmoid(beta)
__global__ void k_lin_pre(const float* alpha, const float* beta, const float* dt, const float* a, float* eg, float* bt, const int* gd) { if (gd[2]) return; TOK(alpha); TOK(beta); TOK(eg); TOK(bt);
    int h = threadIdx.x;
    if (h >= 48) return;
    float al = alpha[h] + dt[h];
    eg[h] = expf((al > 20.f ? al : log1pf(expf(al))) * a[h]);
    bt[h] = sigm(beta[h]);
}
// causal conv, kernel 4, then SiLU. hist = [3 rows before the pass][one row per token]; gd[7] = tokens kept from the last pass
__global__ void k_conv4(const float* x, float* hist, const float* w, float* c, int T, const int* gd) { if (gd[2]) return;
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= HD) return;
    const int k = gd[7];
    float h0 = hist[(size_t)k * HD + ch], h1 = hist[(size_t)(k + 1) * HD + ch], h2 = hist[(size_t)(k + 2) * HD + ch];
    hist[ch] = h0; hist[HD + ch] = h1; hist[2 * HD + ch] = h2;
    const float w0 = w[ch * 4], w1 = w[ch * 4 + 1], w2 = w[ch * 4 + 2], w3 = w[ch * 4 + 3];
    for (int t = 0; t < T; ++t) {
        const float xv = Q4_XT(x, t)[ch];
        Q4_YT(c, t)[ch] = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv);
        hist[(size_t)(3 + t) * HD + ch] = xv;
        h0 = h1; h1 = h2; h2 = xv;
    }
}
__global__ void k_l2(float* c, const int* gd) { if (gd[2]) return; TOK(c);                              // q heads 0..15 and k heads 16..31, 128 wide
    __shared__ float red[8];
    float* p = c + blockIdx.x * 128 + threadIdx.x;
    float v = *p;
    *p = v * rsqrtf(block_sum(v * v, red) + EPS);
}
// one block per value head: S = eg S + ((v - eg S k) beta) k^T, o = S q / sqrt(128), token after token. A warp walks a state row
// as 32 float4 and keeps it in registers for all tokens of the pass. Reads S0 or S1 (gd[6]) and writes the other one; the inputs
// of every token go to sv so that k_delta_replay can redo a prefix of the pass.
#define DELTA_STEP(s, k0, k1, k2, k3, e, vv, b) { \
    float sk = s.x * k0 + s.y * k1 + s.z * k2 + s.w * k3; \
    for (int o = 16; o > 0; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o); \
    const float d = (vv - e * sk) * b; \
    s.x = s.x * e + d * k0; s.y = s.y * e + d * k1; s.z = s.z * e + d * k2; s.w = s.w * e + d * k3; }
__global__ void __launch_bounds__(1024) k_delta(float* S0, float* S1, float* sv, const float* c, const float* eg, const float* bt, float* O, int T, const int* gd) { if (gd[2]) return;
    __shared__ float ks[Q4_TB * 128], qs[Q4_TB * 128];
    const float* Sr = gd[6] ? S1 : S0; float* Sw = gd[6] ? S0 : S1;
    const int h = blockIdx.x, hk = h % 16, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    for (int i = tid; i < T * 128; i += 1024) {
        const float* ct = Q4_XT(c, i >> 7);
        ks[i] = ct[2048 + hk * 128 + (i & 127)]; qs[i] = ct[hk * 128 + (i & 127)] * 0.08838834764831845f;
        if (h < 16) sv[(size_t)(i >> 7) * SVN + hk * 128 + (i & 127)] = ks[i];
    }
    __syncthreads();
    for (int j = w; j < 128; j += 32) {
        const size_t ro = ((size_t)h * 128 + j) * 128;
        float4 s = ((const float4*)(Sr + ro))[l];
        for (int t = 0; t < T; ++t) {
            const float* k = ks + t * 128 + 4 * l; const float* q = qs + t * 128 + 4 * l;
            const float k0 = k[0], k1 = k[1], k2 = k[2], k3 = k[3], e = Q4_XT(eg, t)[h], vv = Q4_XT(c, t)[4096 + h * 128 + j], b = Q4_XT(bt, t)[h];
            if (l == 0) { sv[(size_t)t * SVN + 2048 + h * 128 + j] = vv; if (j == 0) { sv[(size_t)t * SVN + 8192 + h] = e; sv[(size_t)t * SVN + 8240 + h] = b; } }
            DELTA_STEP(s, k0, k1, k2, k3, e, vv, b)
            float o2 = s.x * q[0] + s.y * q[1] + s.z * q[2] + s.w * q[3];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) o2 += __shfl_xor_sync(0xffffffffu, o2, o);
            if (l == 0) Q4_YT(O, t)[h * 128 + j] = o2;
        }
        ((float4*)(Sw + ro))[l] = s;
    }
}
// the first n updates of the last pass again: Sw = Sr after n tokens
__global__ void __launch_bounds__(1024) k_delta_replay(const float* Sr, float* Sw, const float* sv, int n) {
    const int h = blockIdx.x, hk = h % 16, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int j = w; j < 128; j += 32) {
        const size_t ro = ((size_t)h * 128 + j) * 128;
        float4 s = ((const float4*)(Sr + ro))[l];
        for (int t = 0; t < n; ++t) {
            const float* v = sv + (size_t)t * SVN;
            const float* k = v + hk * 128 + 4 * l;
            const float k0 = k[0], k1 = k[1], k2 = k[2], k3 = k[3], e = v[8192 + h], vv = v[2048 + h * 128 + j], b = v[8240 + h];
            DELTA_STEP(s, k0, k1, k2, k3, e, vv, b)
        }
        ((float4*)(Sw + ro))[l] = s;
    }
}
__global__ void k_gnorm(const float* O, const float* z, const float* w, float* out, const int* gd) { if (gd[2]) return; TOK(O); TOK(z); TOK(out);   // per head RMS norm, sigmoid(z) gate
    __shared__ float red[8];
    int i = blockIdx.x * 128 + threadIdx.x;
    float v = O[i];
    out[i] = v * rsqrtf(block_sum(v * v, red) / 128.f + EPS) * w[threadIdx.x] * sigm(z[i]);
}
// attention: blocks 0..23 = query heads (norm, RoPE, split off the gate), 24..25 = the two KV heads (written to the cache)
__global__ void k_attn_prep(const float* qf, const float* kraw, const float* vraw, const float* qn, const float* kn,
                            float* Q, float* G, float* Kc, float* Vc, const int* ctl, const int* gd) { if (gd[2]) return; TOK(qf); TOK(kraw); TOK(vraw); TOK(Q); TOK(G);
    const int pos = ctl[0] + blockIdx.y;
    __shared__ float xs[256], red[8];
    int b = blockIdx.x, d = threadIdx.x;
    float x = b < 24 ? qf[b * 512 + d] : kraw[(b - 24) * 256 + d];
    x = x * rsqrtf(block_sum(x * x, red) / 256.f + EPS) * (b < 24 ? qn[d] : kn[d]);
    xs[d] = x;
    __syncthreads();
    if (d < 64) {
        int i = d & 31;
        float th = (float)pos * powf(1e7f, -(float)i / 32.f), sn, cs;
        sincosf(th, &sn, &cs);
        x = d < 32 ? xs[i] * cs - xs[i + 32] * sn : xs[i] * sn + xs[i + 32] * cs;
    }
    if (b < 24) { Q[b * 256 + d] = x; G[b * 256 + d] = qf[b * 512 + 256 + d]; }
    else {
        size_t o = ((size_t)pos * 2 + (b - 24)) * 256 + d;
        Kc[o] = x; Vc[o] = vraw[(b - 24) * 256 + d];
    }
}
__global__ void k_attn(const float* Q, const float* G, const float* Kc, const float* Vc, const int* ctl, float* out, const int* gd) { if (gd[2]) return; TOK(Q); TOK(G); TOK(out);
    const int n = ctl[0] + blockIdx.y + 1;
    __shared__ float sc[CTX], q[256], red[8];
    int h = blockIdx.x, g = h / 12, d = threadIdx.x;
    q[d] = Q[h * 256 + d];
    __syncthreads();
    float m = -1e30f;
    for (int t = d; t < n; t += 256) {
        const float* k = Kc + ((size_t)t * 2 + g) * 256;
        float a = 0.f;
        for (int j = 0; j < 256; ++j) a += k[j] * q[j];
        sc[t] = a * 0.0625f;
        m = fmaxf(m, sc[t]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((d & 31) == 0) red[d >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float a = 0.f;
    for (int t = d; t < n; t += 256) { sc[t] = expf(sc[t] - m); a += sc[t]; }
    float tot = block_sum(a, red);
    float o = 0.f;
    for (int t = 0; t < n; ++t) o += sc[t] * Vc[((size_t)t * 2 + g) * 256 + d];
    out[h * 256 + d] = o / tot * sigm(G[h * 256 + d]);
}
__global__ void k_silu_mul(const float* g, const float* u, float* h, int n, const int* gd) { if (gd[2]) return; TOK(g); TOK(u); TOK(h);
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
// h[e][r] = silu(gate row . x) * (up row . x) for the 10 experts in slots sidx[e]; one block per (expert, row), 3 warps per matrix
template <int MODE> __global__ void __launch_bounds__(192) k_n4_gu(const uint8_t* slots, const int* sidx, const float* x, float* h, N4P P, const int* gd) { if (gd[2]) return; TOK(sidx); TOK(x); TOK(h);
    __shared__ float red[6];
    const int wi = threadIdx.x >> 5, lane = threadIdx.x & 31, e = blockIdx.x / FF, r = blockIdx.x % FF, s = (wi % 3) * 32 + lane;
    const uint8_t* row = slots + (size_t)sidx[e] * SLOT + (wi >= 3 ? N4_MAT : 0) + (size_t)r * 1600;
    float a = s < 80 ? n4_sub<MODE>(row, 80, s, x + s * 32, P) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) red[wi] = a;
    __syncthreads();
    if (threadIdx.x == 0) h[blockIdx.x] = silu(red[0] + red[1] + red[2]) * (red[3] + red[4] + red[5]);
}
// D[e][r] = down row r of expert e . h[e]; one warp per (expert, row)
template <int MODE> __global__ void __launch_bounds__(256) k_n4_down(const uint8_t* slots, const int* sidx, const float* h, float* D, N4P P, const int* gd) { if (gd[2]) return; TOK(sidx); TOK(h); TOK(D);
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, e = i / E, r = i % E;
    float a = lane < 20 ? n4_sub<MODE>(slots + (size_t)sidx[e] * SLOT + 2 * N4_MAT + (size_t)r * 400, 20, lane, h + (size_t)e * FF + lane * 32, P) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) D[i] = a;
}
// top 10 of the 512 router logits (ties to the lower index), their softmax weights, and their cache slots from the device table.
// rt: 10 expert ids, then 10 slots (-1 = not in the cache; the host fills it and rewrites sidx)
__global__ void __launch_bounds__(512) k_route(const float* rl, const int* slot_of, int* sidx, float* w10, int* rt, int* ctl, int il, const int* gd) { if (gd[2]) return; TOK(rl); TOK(sidx); TOK(w10);
    rt += blockIdx.y * 2 * TOPE;
    __shared__ float wv[16], ov[TOPE];
    __shared__ int wi[16], ord[TOPE];
    const int i = threadIdx.x;
    const float mine = rl[i];
    bool taken = false;
    for (int r = 0; r < TOPE; ++r) {                         // the largest logit not yet taken, ties to the lower index
        float bv = taken ? -INFINITY : mine; int bi = i;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float cv = __shfl_xor_sync(0xffffffffu, bv, o); const int ci = __shfl_xor_sync(0xffffffffu, bi, o);
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
        }
        if ((i & 31) == 0) { wv[i >> 5] = bv; wi[i >> 5] = bi; }
        __syncthreads();
        float gv = wv[0]; int gi = wi[0];
        for (int w = 1; w < 16; ++w) if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
        if (i == 0) { ord[r] = gi; ov[r] = gv; }
        if (gi == i) taken = true;
        __syncthreads();
    }
    if (i < TOPE) {
        float tot = 0.f;
        for (int k = 0; k < TOPE; ++k) tot += expf(ov[k] - ov[0]);
        const int id = ord[i], s = slot_of[id];
        w10[i] = expf(ov[i] - ov[0]) / tot;
        sidx[i] = s < 0 ? 0 : s; rt[i] = id; rt[TOPE + i] = s;
        if (s < 0) ctl[2] = il + 1;
    }
    if (i == 0) ctl[5] = il + 1;
}
// control block (ints): [0] position, [2] 0 or 1 + the layer whose routing missed the cache (every kernel returns at once
// while it is set), [5] 1 + the last layer routed, [16 + 20 il ..] the 10 expert ids and 10 slots picked in layer il.
// index of the largest logit (ties to the lower index) -> out[0]
__global__ void __launch_bounds__(1024) k_argmax(const float* v, int n, int* out, const int* gd) { if (gd[2]) return; TOK(v);
    __shared__ float wv[32];
    __shared__ int wi[32];
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) { const float x = v[i]; if (x > bv) { bv = x; bi = i; } }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float cv = __shfl_xor_sync(0xffffffffu, bv, o); const int ci = __shfl_xor_sync(0xffffffffu, bi, o);
        if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
    }
    if ((threadIdx.x & 31) == 0) { wv[threadIdx.x >> 5] = bv; wi[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; ++w) if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) { bv = wv[w]; bi = wi[w]; }
        out[blockIdx.y] = bi;
    }
}
// drafter tap: mean of the 4 residual streams at a layer input -> slot of the tap buffer (5 slots of 2560)
__global__ void k_tap(const float* res, float* tap, int slot, const int* gd) { if (gd[2]) return; TOK(res); TOK(tap);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < E) tap[slot * E + i] = 0.25f * (res[i] + res[E + i] + res[2 * E + i] + res[3 * E + i]);
}
// out = sum_e w[e] D[e] + shared * sigmoid(shared gate)
__global__ void k_moe_out(const float* D, const float* w, const float* ys, const float* sg, float* out, const int* gd) { if (gd[2]) return; TOK(D); TOK(w); TOK(ys); TOK(sg); TOK(out);
    int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= E) return;
    float a = ys[r] * sigm(sg[0]);
    for (int e = 0; e < TOPE; ++e) a += w[e] * D[e * E + r];
    out[r] = a;
}
// PLE: 16 IQ4_NL rows of 160 -> emb[2560]
__global__ void k_ple_emb(const uint8_t* rows, float* emb, const int* gd) { if (gd[2]) return; TOK(rows); TOK(emb);
    int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= E) return;
    int h = n / 160, r = n % 160, j = r & 31;
    const uint8_t* p = rows + h * 90 + (r >> 5) * 18;
    uint8_t q = p[2 + (j & 15)];
    emb[n] = q4_half(p) * (float)kvalues_iq4nl[j < 16 ? q & 15 : q >> 4];
}
__global__ void k_ple_gate(const float* key, const float* query, const float* value, float* gated, const int* gd) { if (gd[2]) return; TOK(key); TOK(query); TOK(value); TOK(gated);   // one block per stream
    __shared__ float red[8];
    int c = blockIdx.x;
    float a = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) a += key[c * E + i] * query[c * E + i];
    float s = block_sum(a, red) * rsqrtf((float)E);
    float g = sigm((s < 0.f ? -1.f : s > 0.f ? 1.f : 0.f) * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    for (int i = threadIdx.x; i < E; i += 256) gated[c * E + i] = value[i] * g;
}
// depthwise causal conv, 4 taps, dilation 3, over the normed gated value; res += gated + SiLU(conv)
__global__ void k_ple_conv(const float* nrm, const float* gated, float* hist, const float* w, float* res, int T, const int* gd) { if (gd[2]) return;
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= HD) return;
    const int k = gd[7];                                     // hist = [9 rows before the pass][one row per token]
    float h[9 + Q4_TB];
    for (int r = 0; r < 9; ++r) h[r] = hist[(size_t)(k + r) * HD + ch];
    for (int r = 0; r < 9; ++r) hist[(size_t)r * HD + ch] = h[r];
    for (int t = 0; t < T; ++t) {
        const float x = Q4_XT(nrm, t)[ch];
        const float a = w[ch * 4] * h[t] + w[ch * 4 + 1] * h[t + 3] + w[ch * 4 + 2] * h[t + 6] + w[ch * 4 + 3] * x;
        Q4_YT(res, t)[ch] += Q4_XT(gated, t)[ch] + silu(a);
        h[9 + t] = x;
        hist[(size_t)(9 + t) * HD + ch] = x;
    }
}

// ---------------------------------------------------------------- host side
struct Ten { int ty = -1, nd = 0, file = 0; long long d[3] = {1, 1, 1}; unsigned long long off = 0, bytes = 0;
             const uint8_t* host = nullptr; uint8_t *dev = nullptr, *pin = nullptr; };
struct Layer { bool recr; float *S = nullptr, *S2 = nullptr, *sv = nullptr, *conv = nullptr, *Kc = nullptr, *Vc = nullptr, *ckS[2] = {nullptr, nullptr}, *ckc[2] = {nullptr, nullptr}; };
struct Q4 {
    std::map<std::string, Ten> T;
    std::vector<const uint8_t*> maps;
    unsigned long long ple_off[16], ple_voc[16];
    cudaStream_t s = nullptr;
    Layer L[NL];
    // work buffers
    float *x, *res, *xn, *lo, *gate, *mixed, *inj, *out, *qkv, *z, *al, *be, *eg, *bt, *c, *O, *flat, *qf, *kr, *vr, *Q, *G, *att,
          *rl, *gu, *hh, *D, *sg, *sgu, *sh, *ys, *w10, *emb, *key, *val, *qry, *gated, *nrm, *ple_hist, *logits, *tap, *h_tap;
    int *sidx, *ctl, *slot_dev, *rt; uint8_t *slots, *ple_rows, *stage, *drow;
    cudaGraphExec_t g[Q4_TB + 1][NL + 2]; bool built[Q4_TB + 1] = {}; int *h_ctl, *h_upd; unsigned n_upd = 0;
    float* ckp[2] = {nullptr, nullptr};                        // checkpoints: PLE history rows
    int par = 0, kprev = 0;                                    // which delta net buffer is current; tokens kept from the last pass
    int nt = 1; uint8_t* arena = nullptr; size_t aused = 0;      // tokens in the current pass; per token work buffers
    int la = 0, lb = NL, device = 0; long long n_ev = 0; double t_fill = 0, t_det = 0; bool ple_pending = false; float* h_res;          // layers [lo, hi) live on this GPU
    float h_rl[NEXP], h_w[TOPE]; int h_sidx[TOPE];
    // expert cache
    int nslot = 0; std::vector<int> slot_of, slot_key; std::vector<long long> slot_use; long long tick = 0, miss = 0, uses = 0;
    std::vector<int> toks;
    Ten& t(const std::string& n) { auto it = T.find(n); if (it == T.end()) { printf("missing tensor %s\n", n.c_str()); exit(1); } return it->second; }
    Ten& tl(int il, const char* n) { return t("blk." + std::to_string(il) + "." + n); }
};
static const uint8_t* map_file(const char* path) {
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { printf("cannot open %s\n", path); exit(1); }
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const uint8_t* p = m ? (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (!p) { printf("cannot map %s\n", path); exit(1); }
    return p;
}
struct Q4;
static void abuf(Q4& m, float** p, size_t n);                              // n floats in the per token arena
static void fbuf(float** p, size_t n) { CK(cudaMalloc(p, n * 4)); CK(cudaMemset(*p, 0, n * 4)); }
static void abuf(Q4& m, float** p, size_t n) {
    m.aused = (m.aused + 63) & ~(size_t)63;
    *p = (float*)(m.arena + m.aused);
    m.aused += n * 4;
    if (m.aused > Q4_ARENA) { printf("per token arena too small\n"); exit(1); }
}
static bool in_range(const std::string& n, int lo, int hi) {                // does a dense tensor belong to layers [lo, hi)?
    if (!n.compare(0, 4, "blk.")) { const int il = atoi(n.c_str() + 4); return il >= lo && il < hi; }
    if (!n.compare(0, 6, "output")) return hi == NL;
    return lo == 0;
}
static bool load(Q4& m, const char* manifest, int nslot, bool pin, Q4* share) {
  if (share) {                                                               // same file, same host copies of the experts
    m.T = share->T; m.maps = share->maps;
    memcpy(m.ple_off, share->ple_off, sizeof m.ple_off); memcpy(m.ple_voc, share->ple_voc, sizeof m.ple_voc);
    for (auto& kv : m.T) kv.second.dev = nullptr;
  } else {
    FILE* f = fopen(manifest, "r");
    if (!f) { printf("cannot read %s (run: py tools\\q4_manifest.py)\n", manifest); return false; }
    char line[2048], name[512];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == 'F') {
            int idx; char* p = line + 2; idx = strtol(p, &p, 10); while (*p == ' ') ++p;
            p[strcspn(p, "\r\n")] = 0;
            if ((int)m.maps.size() <= idx) m.maps.resize(idx + 1);
            m.maps[idx] = map_file(p);
        } else if (line[0] == 'T') {
            Ten t;
            sscanf(line + 2, "%511s %d %d %lld %lld %lld %d %llu %llu", name, &t.ty, &t.nd, &t.d[0], &t.d[1], &t.d[2], &t.file, &t.off, &t.bytes);
            m.T[name] = t;
        } else if (!strncmp(line, "PLE_OFF", 7) || !strncmp(line, "PLE_VOC", 7)) {
            char* p = line + 7;
            for (int i = 0; i < 16; ++i) (line[5] == 'F' ? m.ple_off : m.ple_voc)[i] = strtoull(p, &p, 10);
        }
    }
    fclose(f);
  }
    CK(cudaStreamCreate(&m.s));
    size_t dense = 0;
    for (auto& kv : m.T) {
        Ten& t = kv.second;
        if (!share) t.host = m.maps[t.file] + t.off;
        if (kv.first.find("_exps.") != std::string::npos || kv.first == "per_layer_token_embd.weight" || kv.first == "token_embd.weight") continue;
        if (!in_range(kv.first, m.la, m.lb)) continue;
        CK(cudaMalloc(&t.dev, t.bytes));
        CK(cudaMemcpy(t.dev, t.host, t.bytes, cudaMemcpyHostToDevice));
        dense += t.bytes;
        if (t.ty == Q4T_Q8 && t.d[0] % 32 == 0 && t.d[0] <= 10240) {      // aligned layout for the fast matvec
            k_q8_to_q8r<<<(unsigned)(t.nd > 1 ? t.d[1] : 1), 256, 0, m.s>>>(t.dev, (int)t.d[0]);
            t.ty = Q4T_Q8R;
        }
        if (t.ty == Q4T_Q6K && t.nd > 1 && t.d[0] % 256 == 0) {             // same values, aligned layout
            const int ns = (int)t.d[0] / 32, rows = (int)t.d[1];
            uint8_t* q6a;
            CK(cudaMalloc(&q6a, (size_t)rows * ns * 28));
            k_q6k_to_q6a<<<(unsigned)(((long long)rows * ns + 255) / 256), 256, 0, m.s>>>(t.dev, q6a, ns, rows);
            CK(cudaStreamSynchronize(m.s));
            CK(cudaFree(t.dev));
            t.dev = q6a; t.ty = Q4T_Q6A; dense += (size_t)rows * ns * 28 - t.bytes;
        }
    }
    if (pin && !share) {                                                               // experts into page locked RAM: a miss is then one fast copy
        std::vector<Ten*> ex;
        for (auto& kv : m.T) if (kv.first.find("_exps.") != std::string::npos) ex.push_back(&kv.second);
        size_t tot = 0;
        for (Ten* x : ex) { void* p; CK(cudaHostAlloc(&p, x->bytes, cudaHostAllocDefault)); x->pin = (uint8_t*)p; tot += x->bytes; }
        std::atomic<size_t> next(0);
        std::vector<std::thread> th;
        for (int w = 0; w < 8; ++w) th.emplace_back([&] {
            for (size_t i; (i = next++) < ex.size();) { memcpy(ex[i]->pin, ex[i]->host, ex[i]->bytes); ex[i]->host = ex[i]->pin; }
        });
        for (auto& x : th) x.join();
        printf("experts in page locked RAM: %.1f GiB\n", tot / 1073741824.0);
    }
    for (int il = 0; il < NL; ++il) {
        Layer& l = m.L[il];
        l.recr = (il + 1) % 4 != 0;
        if (il < m.la || il >= m.lb) continue;
        if (l.recr) { fbuf(&l.S, 48ull * 128 * 128); fbuf(&l.S2, 48ull * 128 * 128); fbuf(&l.sv, (size_t)Q4_TB * SVN); fbuf(&l.conv, (3ull + Q4_TB) * HD); }
        else { fbuf(&l.Kc, (size_t)CTX * 512); fbuf(&l.Vc, (size_t)CTX * 512); }
    }
    CK(cudaMalloc(&m.arena, Q4_TB * Q4_ARENA)); CK(cudaMemset(m.arena, 0, Q4_TB * Q4_ARENA));
    abuf(m, &m.x, E); abuf(m, &m.res, HD); abuf(m, &m.xn, HD); abuf(m, &m.lo, 320); abuf(m, &m.gate, HD); abuf(m, &m.mixed, E); abuf(m, &m.inj, 32);
    abuf(m, &m.out, E); abuf(m, &m.qkv, HD); abuf(m, &m.z, 6144); abuf(m, &m.al, 64); abuf(m, &m.be, 64); abuf(m, &m.eg, 64); abuf(m, &m.bt, 64);
    abuf(m, &m.c, HD); abuf(m, &m.O, 6144); abuf(m, &m.flat, 6144); abuf(m, &m.qf, 12288); abuf(m, &m.kr, 512); abuf(m, &m.vr, 512); abuf(m, &m.Q, 6144);
    abuf(m, &m.G, 6144); abuf(m, &m.att, 6144); abuf(m, &m.rl, NEXP); abuf(m, &m.gu, 2ull * TOPE * FF); abuf(m, &m.hh, (size_t)TOPE * FF);
    abuf(m, &m.D, (size_t)TOPE * E); abuf(m, &m.sg, 32); abuf(m, &m.sgu, 2 * FF); abuf(m, &m.sh, FF); abuf(m, &m.ys, E); abuf(m, &m.w10, 32);
    abuf(m, &m.emb, E); abuf(m, &m.key, HD); abuf(m, &m.val, E); abuf(m, &m.qry, HD); abuf(m, &m.gated, HD); abuf(m, &m.nrm, HD); fbuf(&m.ple_hist, (9ull + Q4_TB) * HD);
    abuf(m, &m.logits, NVOC); abuf(m, &m.tap, 5 * E);
    { void* p; CK(cudaHostAlloc(&p, Q4_TB * 5 * E * 4, cudaHostAllocPortable)); m.h_tap = (float*)p; }
    abuf(m, (float**)&m.sidx, 16); abuf(m, (float**)&m.ple_rows, 360); abuf(m, (float**)&m.drow, 680);
    m.nslot = nslot;
    CK(cudaMalloc(&m.slots, (size_t)nslot * SLOT)); CK(cudaMalloc(&m.stage, Q4_TB * TOPE * RAW)); CK(cudaMallocHost(&m.h_upd, 4096 * 4));
    CK(cudaMalloc(&m.ctl, CTLN * 4)); CK(cudaMemset(m.ctl, 0, CTLN * 4)); m.rt = m.ctl + 16;
    CK(cudaMallocHost(&m.h_ctl, CTLN * 4)); { void* p; CK(cudaHostAlloc(&p, Q4_TB * HD * 4, cudaHostAllocPortable)); m.h_res = (float*)p; }
    CK(cudaMalloc(&m.slot_dev, (size_t)NL * NEXP * 4)); CK(cudaMemset(m.slot_dev, 0xff, (size_t)NL * NEXP * 4));

    if (!n4_check_tables()) { printf("codebook values outside the N4 code range\n"); return false; }
    m.slot_of.assign(NL * NEXP, -1); m.slot_key.assign(nslot, -1); m.slot_use.assign(nslot, 0);
    printf("device %d, layers %d to %d: %zu tensors, dense %.2f GiB on the GPU, expert cache %d slots (%.1f GiB)\n", m.device, m.la, m.lb - 1, m.T.size(), dense / 1073741824.0, nslot,
           (double)nslot * SLOT / 1073741824.0);
    return true;
}
static void mv(Q4& m, const Ten& w, const float* x, float* y) {            // y = W x for a dense tensor
    int K = (int)w.d[0], rows = w.nd > 1 ? (int)w.d[1] : 1;
    q4_mvw(m.s, w.ty, w.dev, rows, K, x, y, m.nt, m.ctl);
}
static int slot_fill(Q4& m, int il, int e, int k = 0) {            // k: which staging area (one per miss of a batch)                               // bring an expert into the least recently used slot
    const int key = il * NEXP + e;
    ++m.miss;
    int s = 0;
    for (int i = 1; i < m.nslot; ++i) if (m.slot_use[i] < m.slot_use[s]) s = i;
    int* upd = m.h_upd + 2 * (m.n_upd++ & 2047); upd[0] = -1; upd[1] = s;      // ring: entries stay valid until the next sync
    uint8_t* st = m.stage + (size_t)k * RAW;
    if (m.slot_key[s] >= 0) {
        m.slot_of[m.slot_key[s]] = -1;
        CK(cudaMemcpyAsync(m.slot_dev + m.slot_key[s], &upd[0], 4, cudaMemcpyHostToDevice, m.s));
    }
    const Ten &g = m.tl(il, "ffn_gate_exps.weight"), &u = m.tl(il, "ffn_up_exps.weight"), &d = m.tl(il, "ffn_down_exps.weight");
    const size_t gb = g.bytes / NEXP, db = d.bytes / NEXP;
    uint8_t* base = m.slots + (size_t)s * SLOT;                              // raw bytes to the staging buffer, then N4 into the slot
    CK(cudaMemcpyAsync(st, g.host + (size_t)e * gb, gb, cudaMemcpyHostToDevice, m.s));
    CK(cudaMemcpyAsync(st + GU_MAX, u.host + (size_t)e * gb, gb, cudaMemcpyHostToDevice, m.s));
    CK(cudaMemcpyAsync(st + 2 * GU_MAX, d.host + (size_t)e * db, db, cudaMemcpyHostToDevice, m.s));
    q4_to_n4(m.s, g.ty, st, base, FF, E);
    q4_to_n4(m.s, u.ty, st + GU_MAX, base + N4_MAT, FF, E);
    q4_to_n4(m.s, d.ty, st + 2 * GU_MAX, base + 2 * N4_MAT, E, FF);
    CK(cudaMemcpyAsync(m.slot_dev + key, &upd[1], 4, cudaMemcpyHostToDevice, m.s));
    m.slot_key[s] = key; m.slot_of[key] = s; m.slot_use[s] = ++m.tick;
    return s;
}
static std::string g_dir = "cache\\";                                    // where the hot lists live
static std::string hot_path(const Q4& m) { return g_dir + "q4_hot_" + std::to_string(m.la) + "_" + std::to_string(m.lb) + ".bin"; }
static void hot_save(Q4& m) {                                              // expert keys of the cache, most recently used first
    std::vector<std::pair<long long, int>> v;
    for (int s = 0; s < m.nslot; ++s) if (m.slot_key[s] >= 0) v.push_back({-m.slot_use[s], m.slot_key[s]});
    std::sort(v.begin(), v.end());
    FILE* fo = fopen(hot_path(m).c_str(), "wb");
    if (!fo) return;
    for (auto& p : v) fwrite(&p.second, 4, 1, fo);
    fclose(fo);
}
static int hot_load(Q4& m) {                                               // fill the cache from the saved list (device is current)
    FILE* fi = fopen(hot_path(m).c_str(), "rb");
    if (!fi) return 0;
    std::vector<int> keys; int k;
    while (fread(&k, 4, 1, fi) == 1) if (k >= m.la * NEXP && k < m.lb * NEXP) keys.push_back(k);
    fclose(fi);
    if ((int)keys.size() > m.nslot) keys.resize(m.nslot);
    for (int i = (int)keys.size() - 1, n = 0; i >= 0; --i) {              // least recent first, so the most recent ends up newest
        if (m.slot_of[keys[i]] < 0) slot_fill(m, keys[i] / NEXP, keys[i] % NEXP, n++ % (Q4_TB * TOPE));
        if (n % (Q4_TB * TOPE) == 0) CK(cudaStreamSynchronize(m.s));
    }
    CK(cudaStreamSynchronize(m.s));
    m.miss = 0;
    return (int)keys.size();
}
static int expert_slot(Q4& m, int il, int e) {                             // host side lookup (the --dump path)
    const int s = m.slot_of[il * NEXP + e];
    ++m.uses;
    if (s < 0) return slot_fill(m, il, e);
    m.slot_use[s] = ++m.tick;
    return s;
}
// mixed = block input, inj = scatter weights (raw, scaled in k_hc_combine)
static void hc_mix(Q4& m, const std::string& pre, bool inject) {
    k_hc_norm<<<dim3(HC, m.nt), 1024, 0, m.s>>>(m.res, (const float*)m.t(pre + "_norm.weight").dev, m.xn, m.ctl);
    mv(m, m.t(pre + "_down.weight"), m.xn, m.lo);
    k_scale_silu<<<dim3(2, m.nt), 256, 0, m.s>>>(m.lo, 320, 1.f / HC, m.ctl);
    mv(m, m.t(pre + "_up.weight"), m.lo, m.gate);
    k_hc_mixed<<<dim3(E / 256, m.nt), 256, 0, m.s>>>(m.xn, m.gate, m.mixed, m.ctl);
    if (inject) mv(m, m.t(pre + "_inject.weight"), m.xn, m.inj);
}
struct PlePool {                                                            // 16 threads copy the 90 byte rows (16 per token)
    std::mutex mu; std::condition_variable cv, done_cv;
    const uint8_t* src[16 * Q4_TB]; uint8_t* rows = nullptr; int gen = 0, left = 0, n = 0;
    void start() {
        for (int w = 0; w < 16; ++w) std::thread([this, w] {
            int seen = 0;
            for (;;) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return gen != seen; });
                seen = gen;
                const int cnt = n;
                lk.unlock();
                for (int i = w; i < cnt; i += 16) memcpy(rows + i * 90, src[i], 90);
                lk.lock();
                if (--left == 0) done_cv.notify_one();
            }
        }).detach();
    }
    void kick(int rows_n) { { std::lock_guard<std::mutex> lk(mu); ++gen; left = 16; n = rows_n; } cv.notify_all(); }
    void wait() { std::unique_lock<std::mutex> lk(mu); done_cv.wait(lk, [&] { return left == 0; }); }
};
static PlePool g_ple;
static void ple_finish(Q4& m) {                                             // rows to the GPU; must run before segment 1 is launched
    if (!m.ple_pending) return;
    g_ple.wait();
    for (int t = 0; t < m.nt; ++t) CK(cudaMemcpyAsync(m.ple_rows + (size_t)t * Q4_ARENA, g_ple.rows + t * 1440, 1440, cudaMemcpyHostToDevice, m.s));
    m.ple_pending = false;
}
// start fetching the PLE rows of T tokens: hashes of the 2-grams and 3-grams ending at each token
static void ple_host(Q4& m, const int* toks, int T) {
    const unsigned long long MULT[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    const long long EOS = 248044;
    const Ten& tab = m.t("per_layer_token_embd.weight");
    const int np = (int)m.toks.size();
    for (int t = 0; t < T; ++t) {
        long long ctx[3] = {toks[t], EOS, EOS};
        bool stop = false;
        for (int s = 1; s <= 2; ++s) {
            const int at = np + t - s;                                       // absolute position of the earlier token
            long long v = (!stop && at >= 0) ? (at >= np ? toks[at - np] : m.toks[at]) : -1;
            stop = stop || v < 0 || v == EOS;
            ctx[s] = stop ? EOS : v;
        }
        for (int n = 2; n <= 3; ++n) {
            unsigned long long mixed = (unsigned long long)ctx[0] * MULT[0];
            for (int j = 1; j < n; ++j) mixed ^= (unsigned long long)ctx[j] * MULT[j];
            for (int g = 0; g < 8; ++g) {
                const int h = (n - 2) * 8 + g;
                g_ple.src[t * 16 + h] = tab.host + (mixed % m.ple_voc[h] + m.ple_off[h]) * 90ull;
            }
        }
    }
    g_ple.kick(16 * T);
    m.ple_pending = true;
}
static void ple_gpu(Q4& m) {
    k_ple_emb<<<dim3(E / 256, m.nt), 256, 0, m.s>>>(m.ple_rows, m.emb, m.ctl);
    mv(m, m.tl(1, "ple_key.weight"), m.emb, m.gate);                       // gate buffer reused for the raw key
    mv(m, m.tl(1, "ple_value.weight"), m.emb, m.val);
    k_hc_norm<<<dim3(HC, m.nt), 1024, 0, m.s>>>(m.gate, (const float*)m.tl(1, "ple_norm_key.weight").dev, m.key, m.ctl);
    k_hc_norm<<<dim3(HC, m.nt), 1024, 0, m.s>>>(m.res, (const float*)m.tl(1, "ple_norm_query.weight").dev, m.qry, m.ctl);
    k_ple_gate<<<dim3(HC, m.nt), 256, 0, m.s>>>(m.key, m.qry, m.val, m.gated, m.ctl);
    k_hc_norm<<<dim3(HC, m.nt), 1024, 0, m.s>>>(m.gated, (const float*)m.tl(1, "ple_norm_conv.weight").dev, m.nrm, m.ctl);
    k_ple_conv<<<HD / 256, 256, 0, m.s>>>(m.nrm, m.gated, m.ple_hist, (const float*)m.tl(1, "ple_conv1d.weight").dev, m.res, m.nt, m.ctl);
}
static void pre(Q4& m, int il) {                                           // a layer up to its router logits
    Layer& l = m.L[il];
    const std::string b = "blk." + std::to_string(il) + ".";
    if (il == 1) ple_gpu(m);
    { static const int TAPS[5] = {6, 16, 26, 36, 46};                       // layer inputs the drafter reads
      for (int k = 0; k < 5; ++k) if (TAPS[k] == il) k_tap<<<dim3(E / 256, m.nt), 256, 0, m.s>>>(m.res, m.tap, k, m.ctl); }
    hc_mix(m, b + "hc_attn", true);
    if (l.recr) {
        mv(m, m.tl(il, "attn_qkv.weight"), m.mixed, m.qkv);
        mv(m, m.tl(il, "attn_gate.weight"), m.mixed, m.z);
        mv(m, m.tl(il, "ssm_beta.weight"), m.mixed, m.be);
        mv(m, m.tl(il, "ssm_alpha.weight"), m.mixed, m.al);
        k_lin_pre<<<dim3(1, m.nt), 64, 0, m.s>>>(m.al, m.be, (const float*)m.tl(il, "ssm_dt.bias").dev, (const float*)m.tl(il, "ssm_a").dev, m.eg, m.bt, m.ctl);
        k_conv4<<<HD / 256, 256, 0, m.s>>>(m.qkv, l.conv, (const float*)m.tl(il, "ssm_conv1d.weight").dev, m.c, m.nt, m.ctl);
        k_l2<<<dim3(32, m.nt), 128, 0, m.s>>>(m.c, m.ctl);
        k_delta<<<48, 1024, 0, m.s>>>(l.S, l.S2, l.sv, m.c, m.eg, m.bt, m.O, m.nt, m.ctl);
        k_gnorm<<<dim3(48, m.nt), 128, 0, m.s>>>(m.O, m.z, (const float*)m.tl(il, "ssm_norm.weight").dev, m.flat, m.ctl);
        mv(m, m.tl(il, "ssm_out.weight"), m.flat, m.out);
    } else {
        mv(m, m.tl(il, "attn_q.weight"), m.mixed, m.qf);
        mv(m, m.tl(il, "attn_k.weight"), m.mixed, m.kr);
        mv(m, m.tl(il, "attn_v.weight"), m.mixed, m.vr);
        k_attn_prep<<<dim3(26, m.nt), 256, 0, m.s>>>(m.qf, m.kr, m.vr, (const float*)m.tl(il, "attn_q_norm.weight").dev,
                                         (const float*)m.tl(il, "attn_k_norm.weight").dev, m.Q, m.G, l.Kc, l.Vc, m.ctl, m.ctl);
        k_attn<<<dim3(24, m.nt), 256, 0, m.s>>>(m.Q, m.G, l.Kc, l.Vc, m.ctl, m.att, m.ctl);
        mv(m, m.tl(il, "attn_output.weight"), m.att, m.out);
    }
    k_hc_combine<<<dim3(HD / 256, m.nt), 256, 0, m.s>>>(m.res, m.out, m.inj, m.ctl);
    hc_mix(m, b + "hc_ffn", true);
    mv(m, m.tl(il, "ffn_gate_inp.weight"), m.mixed, m.rl);
}
static void moe(Q4& m, int il) {                                           // experts in sidx with weights w10, shared expert, combine
    const int gty = m.tl(il, "ffn_gate_exps.weight").ty, dty = m.tl(il, "ffn_down_exps.weight").ty;
    if (m.tl(il, "ffn_up_exps.weight").ty != gty) { printf("gate and up expert types differ\n"); exit(1); }
    const N4P pg = n4_params(gty), pd = n4_params(dty);
    if (pg.mode == 1) k_n4_gu<1><<<dim3(TOPE * FF, m.nt), 192, 0, m.s>>>(m.slots, m.sidx, m.mixed, m.hh, pg, m.ctl);
    else if (pg.mode == 2) k_n4_gu<2><<<dim3(TOPE * FF, m.nt), 192, 0, m.s>>>(m.slots, m.sidx, m.mixed, m.hh, pg, m.ctl);
    else k_n4_gu<0><<<dim3(TOPE * FF, m.nt), 192, 0, m.s>>>(m.slots, m.sidx, m.mixed, m.hh, pg, m.ctl);
    if (pd.mode == 1) k_n4_down<1><<<dim3(TOPE * E / 8, m.nt), 256, 0, m.s>>>(m.slots, m.sidx, m.hh, m.D, pd, m.ctl);
    else if (pd.mode == 2) k_n4_down<2><<<dim3(TOPE * E / 8, m.nt), 256, 0, m.s>>>(m.slots, m.sidx, m.hh, m.D, pd, m.ctl);
    else k_n4_down<0><<<dim3(TOPE * E / 8, m.nt), 256, 0, m.s>>>(m.slots, m.sidx, m.hh, m.D, pd, m.ctl);
    mv(m, m.tl(il, "ffn_gate_shexp.weight"), m.mixed, m.sgu);
    mv(m, m.tl(il, "ffn_up_shexp.weight"), m.mixed, m.sgu + FF);
    k_silu_mul<<<dim3((FF + 255) / 256, m.nt), 256, 0, m.s>>>(m.sgu, m.sgu + FF, m.sh, FF, m.ctl);
    mv(m, m.tl(il, "ffn_down_shexp.weight"), m.sh, m.ys);
    mv(m, m.tl(il, "ffn_gate_inp_shexp.weight"), m.mixed, m.sg);
    k_moe_out<<<dim3(E / 256, m.nt), 256, 0, m.s>>>(m.D, m.w10, m.ys, m.sg, m.out, m.ctl);
    k_hc_combine<<<dim3(HD / 256, m.nt), 256, 0, m.s>>>(m.res, m.out, m.inj, m.ctl);
}
static void peek(Q4& m, int il, const int* order) {         // score the earlier predictions for this layer, then predict ahead
    for (int i = 0; i < TOPE; ++i) {
        const bool miss = m.slot_of[il * NEXP + order[i]] < 0;
        ++pk_all; pk_miss += miss;
        for (int a = 0; a < 2; ++a) {
            if (pk_pred[a][il].empty()) continue;
            const float* p = pk_pred[a][il].data();
            int rank = 0;
            for (int j = 0; j < NEXP; ++j) rank += p[j] > p[order[i]];
            for (int k = 0; k < 4; ++k) if (rank < PEEK_P[k]) { ++pk_hit_all[a][k]; pk_hit_miss[a][k] += miss; }
        }
    }
    static std::vector<float> mix(E);
    CK(cudaMemcpy(mix.data(), m.mixed, E * 4, cudaMemcpyDeviceToHost));
    for (int a = 0; a < 2; ++a) {
        const int tl = il + 1 + a;
        if (tl >= m.lb) { if (tl < NL) pk_pred[a][tl].clear(); continue; }
        const float* W = (const float*)m.tl(tl, "ffn_gate_inp.weight").host;
        pk_pred[a][tl].resize(NEXP);
        for (int r = 0; r < NEXP; ++r) { float s = 0.f; for (int j = 0; j < E; ++j) s += W[(size_t)r * E + j] * mix[j]; pk_pred[a][tl][r] = s; }
    }
}
static void route_host(Q4& m, int il) {
    CK(cudaMemcpyAsync(m.h_rl, m.rl, NEXP * 4, cudaMemcpyDeviceToHost, m.s));
    CK(cudaStreamSynchronize(m.s));
    int order[NEXP];
    for (int i = 0; i < NEXP; ++i) order[i] = i;
    std::partial_sort(order, order + TOPE, order + NEXP, [&](int a, int c) { return m.h_rl[a] > m.h_rl[c] || (m.h_rl[a] == m.h_rl[c] && a < c); });
    float tot = 0.f;
    for (int i = 0; i < TOPE; ++i) { m.h_w[i] = expf(m.h_rl[order[i]] - m.h_rl[order[0]]); tot += m.h_w[i]; }
    if (g_peek) peek(m, il, order);
    for (int i = 0; i < TOPE; ++i) { m.h_w[i] /= tot; m.h_sidx[i] = expert_slot(m, il, order[i]); }
    CK(cudaMemcpyAsync(m.sidx, m.h_sidx, TOPE * 4, cudaMemcpyHostToDevice, m.s));
    CK(cudaMemcpyAsync(m.w10, m.h_w, TOPE * 4, cudaMemcpyHostToDevice, m.s));
}
static void route_gpu(Q4& m, int il) {
    k_route<<<dim3(1, m.nt), NEXP, 0, m.s>>>(m.rl, m.slot_dev + (size_t)il * NEXP, m.sidx, m.w10, m.rt + il * Q4_TB * 2 * TOPE, m.ctl, il, m.ctl);
}
static void embed(Q4& m) {
    k_embed_q8<<<dim3(E / 256, m.nt), 256, 0, m.s>>>(m.drow, m.x, m.ctl);
    k_tile<<<dim3(HD / 256, m.nt), 256, 0, m.s>>>(m.x, m.res, m.ctl);
}
static void head(Q4& m) {
    hc_mix(m, "output_hc", false);
    mv(m, m.t("output.weight"), m.mixed, m.logits);
    k_argmax<<<dim3(1, m.nt), 1024, 0, m.s>>>(m.logits, NVOC, m.ctl + 8, m.ctl);                 // control block [8] = greedy token
    CK(cudaMemcpyAsync(m.h_ctl + 8, m.ctl + 8, 32, cudaMemcpyDeviceToHost, m.s));
}
#include "q4_dflash.inc"
// graph sg (lo..hi): experts of layer sg - 1 (not for sg = lo), then layer sg up to its routing (not for sg = hi), then the
// control block to pinned memory. The last graph of a GPU that does not hold the head also sends the residual streams to
// pinned memory for the next GPU. graph NL + 1: the head. One set of graphs per number of tokens in a pass.
static void build_graphs(Q4& m, int T) {
    m.nt = T;
    for (int sg = m.la; sg <= (m.lb == NL ? NL + 1 : m.lb); ++sg) {
        cudaGraph_t gr;
        CK(cudaStreamBeginCapture(m.s, cudaStreamCaptureModeGlobal));
        if (sg > m.lb) head(m);
        else {
            if (sg > m.la) moe(m, sg - 1); else if (m.la == 0) embed(m);
            if (sg < m.lb) { pre(m, sg); route_gpu(m, sg); }
            else if (m.lb != NL) for (int t = 0; t < T; ++t) {
                CK(cudaMemcpyAsync(m.h_res + (size_t)t * HD, Q4_YT(m.res, t), HD * 4, cudaMemcpyDeviceToHost, m.s));
                CK(cudaMemcpyAsync(m.h_tap + (size_t)t * 5 * E, Q4_YT(m.tap, t), 5 * E * 4, cudaMemcpyDeviceToHost, m.s));
            }
            CK(cudaMemcpyAsync(m.h_ctl, m.ctl, CTLN * 4, cudaMemcpyDeviceToHost, m.s));
        }
        CK(cudaStreamEndCapture(m.s, &gr));
        CK(cudaGraphInstantiate(&m.g[T][sg], gr, 0));
        CK(cudaGraphDestroy(gr));
    }
    m.built[T] = true;
}
static void df_prebuild(std::vector<Q4*>& M) {                             // record the pass graphs a drafted pass can need
    for (Q4* m : M) { CK(cudaSetDevice(m->device)); for (int T = 2; T <= g_df.bt; ++T) if (!m->built[T]) build_graphs(*m, T); m->nt = 1; }
}
// this GPU's layers for a pass of T tokens; its device is current, the residual streams (or the token rows) are in place
static void run_range(Q4& m, int pos, int T, bool want_logits, FILE* dump) {
    int c8[8] = {pos, T, 0, g_rope_var, 0, 0, m.par, m.kprev};
    CK(cudaMemcpy(m.ctl, c8, 32, cudaMemcpyHostToDevice));
    int guess[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    if (dump || g_peek || g_exit) {                                              // slow path, one token, host routing
        if (T != 1) { printf("the slow path takes one token at a time\n"); exit(1); }
        m.nt = 1;
        if (m.la == 0) embed(m);
        ple_finish(m);
        for (int il = m.la; il < m.lb; ++il) {
            pre(m, il); route_host(m, il); moe(m, il);
            static std::vector<float> h(HD);
            CK(cudaMemcpyAsync(h.data(), m.res, HD * 4, cudaMemcpyDeviceToHost, m.s));
            CK(cudaStreamSynchronize(m.s));
            if (dump) fwrite(h.data(), 4, HD, dump);
            if (g_exit && m.lb == NL && (il + 1) % 6 == 0 && il + 1 < NL) {     // early exit: head on the residual stream so far
                head(m);
                CK(cudaStreamSynchronize(m.s));
                guess[(il + 1) / 6] = m.h_ctl[8];
            }
        }
        if (m.lb != NL) {
            CK(cudaMemcpyAsync(m.h_res, m.res, HD * 4, cudaMemcpyDeviceToHost, m.s));
            CK(cudaMemcpyAsync(m.h_tap, m.tap, 5 * E * 4, cudaMemcpyDeviceToHost, m.s));
        } else if (want_logits) head(m);
        if (g_df.on && &m == g_df.m) df_inject(m, 1, true);
    } else {
        if (!m.built[T]) build_graphs(m, T);
        m.nt = T;
        cudaGraphExec_t* g = m.g[T];
        static int hs[Q4_TB * TOPE];
        volatile int* hc = m.h_ctl;                                              // written by the GPU while we look at it
        hc[2] = 0; hc[5] = 0;
        int sg = m.la, counted = m.la;                                           // next segment; layers whose picks are in the LRU
        while (sg <= m.lb) {
            if (sg == 1) ple_finish(m);
            CK(cudaGraphLaunch(g[sg], m.s));
            cudaStreamQuery(m.s);                                                // hand the batch to the GPU now
            ++sg;
            long spins = 0;
            while (!hc[2] && sg <= m.lb && hc[5] < sg - AHEAD) { _mm_pause(); if ((++spins & 255) == 0) cudaStreamQuery(m.s); }
            if (sg <= m.lb && !hc[2]) continue;
            auto d0 = std::chrono::steady_clock::now();
            CK(cudaStreamSynchronize(m.s));                                      // end of the range, or a miss
            if (m.h_ctl[2]) m.t_det += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
            const int miss = m.h_ctl[2], last = miss ? miss - 1 : m.lb - 1;
            for (int il = counted; il <= last; ++il) for (int tk = 0; tk < T; ++tk) {
                const int* rt = m.h_ctl + 16 + (il * Q4_TB + tk) * 2 * TOPE;
                for (int i = 0; i < TOPE; ++i) { ++m.uses; if (rt[TOPE + i] >= 0) m.slot_use[rt[TOPE + i]] = ++m.tick; }
            }
            counted = last + 1;
            if (!miss) continue;
            int nk = 0;                                                          // fill, then go on from the next segment
            for (int tk = 0; tk < T; ++tk) {
                const int* rt = m.h_ctl + 16 + (last * Q4_TB + tk) * 2 * TOPE;
                for (int i = 0; i < TOPE; ++i) {
                    int s = rt[TOPE + i];
                    if (s < 0) {                                                 // another token of the pass may have brought it in already
                        s = m.slot_of[last * NEXP + rt[i]];
                        if (s < 0) s = slot_fill(m, last, rt[i], nk++); else m.slot_use[s] = ++m.tick;
                    }
                    hs[tk * TOPE + i] = s;
                }
                CK(cudaMemcpyAsync((char*)m.sidx + (size_t)tk * Q4_ARENA, hs + tk * TOPE, TOPE * 4, cudaMemcpyHostToDevice, m.s));
            }
            c8[5] = last + 1;
            CK(cudaMemcpyAsync(m.ctl, c8, 32, cudaMemcpyHostToDevice, m.s));
            hc[2] = 0; hc[5] = last + 1;
            sg = last + 1;
            ++m.n_ev;
            if (g_fill_sync) {
                auto f0 = std::chrono::steady_clock::now();
                CK(cudaStreamSynchronize(m.s));
                m.t_fill += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
            }
        }
        if (want_logits && m.lb == NL) CK(cudaGraphLaunch(g[NL + 1], m.s));
        if (g_df.on && &m == g_df.m) df_inject(m, T, false);
        if (T > 1) for (int il = m.la; il < m.lb; ++il) {                       // statistics: experts shared between the tokens of the pass
            int ids[Q4_TB * TOPE], n = 0;
            for (int tk = 0; tk < T; ++tk) for (int i = 0; i < TOPE; ++i) ids[n++] = m.h_ctl[16 + (il * Q4_TB + tk) * 2 * TOPE + i];
            std::sort(ids, ids + n);
            const int u = (int)(std::unique(ids, ids + n) - ids);
            g_uniq += u; g_picks += n; g_uniq_by[T] += u; g_picks_by[T] += n;
        }
    }
    CK(cudaStreamSynchronize(m.s));
    if (g_exit && want_logits && m.lb == NL) {
        ++ex_n;
        for (int k = 1; k < 8; ++k) ex_ok[k] += guess[k] == m.h_ctl[8];
    }
}
static void reset_all(std::vector<Q4*>& M) {                               // empty context on every GPU (the expert caches stay)
    for (Q4* m : M) {
        CK(cudaSetDevice(m->device));
        for (int il = m->la; il < m->lb; ++il) if (m->L[il].recr) {
            CK(cudaMemset(m->L[il].S, 0, 48ull * 128 * 128 * 4)); CK(cudaMemset(m->L[il].S2, 0, 48ull * 128 * 128 * 4));
            CK(cudaMemset(m->L[il].conv, 0, (3ull + Q4_TB) * HD * 4));
        }
        CK(cudaMemset(m->ple_hist, 0, (9ull + Q4_TB) * HD * 4));
        m->toks.clear(); m->par = 0; m->kprev = 0;
    }
}
// forward part of a pass of T tokens on every GPU; nothing is final until pass_commit
static void pass_run(std::vector<Q4*>& M, const int* toks, int T, bool want_logits, FILE* dump) {
    const int pos = (int)M[0]->toks.size();
    if (pos + T > CTX) { printf("context full (%d)\n", CTX); exit(1); }
    for (size_t d = 0; d < M.size(); ++d) {
        Q4& m = *M[d];
        CK(cudaSetDevice(m.device));
        m.nt = T;
        if (d == 0) {
            const uint8_t* emb = m.t("token_embd.weight").host;
            for (int t = 0; t < T; ++t) CK(cudaMemcpy(m.drow + (size_t)t * Q4_ARENA, emb + (size_t)toks[t] * 2720, 2720, cudaMemcpyHostToDevice));
            auto p0 = std::chrono::steady_clock::now();
            ple_host(m, toks, T);
            g_t_ple += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
        } else for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(Q4_YT(m.res, t), M[d - 1]->h_res + (size_t)t * HD, HD * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(Q4_YT(m.tap, t), M[d - 1]->h_tap + (size_t)t * 5 * E, 5 * E * 4, cudaMemcpyHostToDevice));
        }
        run_range(m, pos, T, want_logits, dump);
    }
}
// keep the first `keep` tokens of the pass just run
static void pass_commit(std::vector<Q4*>& M, const int* toks, int T, int keep) {
    for (Q4* mp : M) {
        Q4& m = *mp;
        if (keep < T) {                                                          // redo the kept updates of the delta net from the old state
            CK(cudaSetDevice(m.device));
            for (int il = m.la; il < m.lb; ++il) if (m.L[il].recr)
                k_delta_replay<<<48, 1024, 0, m.s>>>(m.par ? m.L[il].S2 : m.L[il].S, m.par ? m.L[il].S : m.L[il].S2, m.L[il].sv, keep);
            CK(cudaStreamSynchronize(m.s));
        }
        m.par ^= 1; m.kprev = keep;
        for (int t = 0; t < keep; ++t) m.toks.push_back(toks[t]);
    }
}
// One pass of T tokens (T = 1: ordinary decode step). With out != nullptr the tokens after the first are drafts: out[t] gets
// the greedy token after token t, drafts are kept while they match, and the number of tokens kept is returned.
static int step_batch(std::vector<Q4*>& M, const int* toks, int T, bool want_logits, FILE* dump, int* out = nullptr) {
    pass_run(M, toks, T, want_logits || out, dump);
    int keep = T;
    if (out) {
        for (int t = 0; t < T; ++t) out[t] = M.back()->h_ctl[8 + t];
        keep = 1;
        while (keep < T && toks[keep] == out[keep - 1]) ++keep;
    }
    pass_commit(M, toks, T, keep);
    return keep;
}
static void step(std::vector<Q4*>& M, int tok, bool want_logits, FILE* dump) { step_batch(M, &tok, 1, want_logits, dump); }
static std::vector<int> int_list(char* p) { std::vector<int> v; while (*p) { v.push_back(strtol(p, &p, 10)); if (*p == ',') ++p; } return v; }
#ifndef Q4_DLL
int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: q4_engine.exe <manifest> --ids 1,2,3 [--gen N] [--dump file] [--pin] [--devices 1,0 --split 24] [--slots 7000,6000]\n"); return 1; }
    std::vector<int> ids, devs = {1}, slots = {5500}; int gen = 0, split = NL / 2; bool pin = false, hot = false, draft_test = false; const char* dflash = nullptr; const char* dumpf = nullptr;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ids") {
            char* p = argv[++i]; static char buf[1 << 16];
            if (!strncmp(p, "file:", 5)) { p += 4; FILE* fi = fopen(p + 1, "r"); if (!fi || !fgets(buf, sizeof buf, fi)) { printf("cannot read %s\n", p + 1); return 1; } fclose(fi); buf[strcspn(buf, "\r\n ")] = 0; p = buf; }
            ids = int_list(p);
        }
        else if (a == "--gen") gen = atoi(argv[++i]);
        else if (a == "--dump") dumpf = argv[++i];
        else if (a == "--slots") slots = int_list(argv[++i]);
        else if (a == "--device" || a == "--devices") devs = int_list(argv[++i]);
        else if (a == "--split") split = atoi(argv[++i]);
        else if (a == "--pin") pin = true;
        else if (a == "--hot") hot = true;
        else if (a == "--draft-test") draft_test = true;
        else if (a == "--dflash") dflash = argv[++i];
        else if (a == "--fill-sync") g_fill_sync = true;
        else if (a == "--peek") g_peek = true;
        else if (a == "--exit-test") g_exit = true;
        else if (a == "--small-l") q4_small_L = atoi(argv[++i]);
    }
    if (devs.size() > 2 || split < 2 || split >= NL) { printf("one or two devices, split between 2 and %d\n", NL - 1); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::vector<Q4*> M;
    for (size_t d = 0; d < devs.size(); ++d) {
        if (d == 0) cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        CK(cudaSetDevice(devs[d]));
        Q4* m = new Q4;
        m->device = devs[d];
        m->la = d == 0 ? 0 : split; m->lb = devs.size() == 1 || d == 1 ? NL : split;
        if (!load(*m, argv[1], slots[d < slots.size() ? d : slots.size() - 1], pin, d ? M[0] : nullptr)) return 1;
        build_graphs(*m, 1);
        if (hot) { double a = secs(); int n = hot_load(*m); printf("device %d: %d experts loaded from the hot list in %.1f s\n", m->device, n, secs() - a); }
        M.push_back(m);
    }
    CK(cudaSetDevice(M[0]->device)); CK(cudaMallocHost(&g_ple.rows, Q4_TB * 16 * 90)); g_ple.start();
    { const char* rv = getenv("SPW_Q4_ROPE"); if (rv) g_rope_var = atoi(rv); }
    if (dflash) { CK(cudaSetDevice(M.back()->device)); if (!df_load(*M.back(), dflash)) return 1; df_build(*M.back()); df_prebuild(M); }
    Q4& mh = *M.back();                                                        // holds the head
    printf("load %.1f s\n", secs());
    auto misses = [&]() { long long n = 0; for (Q4* m : M) n += m->miss; return n; };
    auto uses = [&]() { long long n = 0; for (Q4* m : M) n += m->uses; return n; };
    std::vector<float> lg(NVOC);
    FILE* dump = nullptr;
    auto top = [&](const char* label) {
        CK(cudaSetDevice(mh.device));
        CK(cudaMemcpy(lg.data(), mh.logits, (size_t)NVOC * 4, cudaMemcpyDeviceToHost));
        int best; std::vector<int> o(NVOC);
        for (int i = 0; i < NVOC; ++i) o[i] = i;
        std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        double mx = lg[o[0]], z = 0;
        for (int i = 0; i < NVOC; ++i) z += exp((double)lg[i] - mx);
        printf("%s", label);
        for (int i = 0; i < 5; ++i) printf(" %d=%.3f", o[i], exp((double)lg[o[i]] - mx) / z);
        printf("\n");
        best = o[0];
        return best;
    };
    {   // prompt: all but the last token in passes of up to 8, then the last token alone (it is the one that gets dumped)
        const int n = (int)ids.size() - 1;
        double a = secs();
        for (int i = 0; i < n; i += Q4_TB) step_batch(M, ids.data() + i, std::min(Q4_TB, n - i), false, nullptr);
        if (n > 0) printf("prefill: %d tokens in %.1f ms (%.0f tok/s), cache misses so far %lld of %lld uses\n", n, (secs() - a) * 1e3, n / (secs() - a), misses(), uses());
        if (dumpf) dump = fopen(dumpf, "wb");
        a = secs();
        step(M, ids.back(), true, dump);
        printf("last prompt token (%d): %.1f ms, cache misses so far %lld of %lld uses\n", ids.back(), (secs() - a) * 1e3, misses(), uses());
    }
    if (dump) {
        CK(cudaSetDevice(mh.device));
        CK(cudaMemcpy(lg.data(), mh.logits, (size_t)NVOC * 4, cudaMemcpyDeviceToHost));
        fwrite(lg.data(), 4, NVOC, dump); fclose(dump);
    }
    int next = top("step 0:");
    printf("generated:");
    double gen_ms = 0, z_ms = 0; long long gen_miss = 0, z_n = 0;
    unsigned long long chk = 0; const double gen0 = secs(); const long long gm0 = misses();
    for (int g = 0; g < gen; ++g) {
        if (g_df.on) {                                                          // drafter: [next, drafts] in one verified pass
            int d[Q4_TB], pass[Q4_TB], outg[Q4_TB];
            const int k = std::min(df_draft(M, next, d), gen - g - 1);
            if (k >= 1) {
                pass[0] = next;
                for (int i = 0; i < k; ++i) pass[1 + i] = d[i];
                const double p0 = secs();
                const int keep = step_batch(M, pass, k + 1, true, nullptr, outg);
                g_df.ms_pass += (secs() - p0) * 1e3;
                g_df.drafted += k; g_df.accepted += keep - 1; g_df.hk[k]++; g_df.ha[keep - 1]++; g_df.first_ok += keep > 1;
                for (int i = 0; i < keep; ++i) chk = chk * 1000003ull + (unsigned)pass[i];
                next = outg[keep - 1]; g += keep - 1;
                continue;
            }
        }
        chk = chk * 1000003ull + (unsigned)next;
        double a = secs();
        long long m0 = misses();
        step(M, next, true, nullptr);
        double ms = (secs() - a) * 1e3;
        if (g >= gen / 2) { gen_ms += ms; gen_miss += misses() - m0; if (misses() == m0) { z_ms += ms; ++z_n; } }
        printf(" %d", next); fflush(stdout);
        char label[96]; snprintf(label, sizeof label, "\n  %.1f ms (%lld misses) step %d:", ms, misses() - m0, g + 1);
        if (gen <= 16 || g + 1 == gen) next = top(label); else next = mh.h_ctl[8];
    }
    if (gen > 1) printf("\ngeneration: %d tokens in %.0f ms (%.1f tok/s), %.1f misses per token, checksum %016llx", gen, (secs() - gen0) * 1e3, gen / (secs() - gen0), (double)(misses() - gm0) / gen, chk);
    if (g_df.on) printf("\ndrafter: %lld calls, %lld drafted, %lld accepted (%.0f%%)", g_df.calls, g_df.drafted, g_df.accepted, 100.0 * g_df.accepted / (g_df.drafted ? g_df.drafted : 1));
    if (g_df.on) {
        printf("\n  first draft accepted in %lld of %lld passes; proposed per pass:", g_df.first_ok, g_df.drafted ? g_df.hk[1] + g_df.hk[2] + g_df.hk[3] + g_df.hk[4] + g_df.hk[5] + g_df.hk[6] + g_df.hk[7] : 0);
        for (int i = 1; i < 8; ++i) printf(" %d:%lld", i, g_df.hk[i]);
        printf("; drafter %.1f ms per call, verified pass %.1f ms on average; accepted per pass:", g_df.ms_draft / (g_df.calls ? g_df.calls : 1), g_df.ms_pass / (g_df.first_ok + g_df.ha[0] ? g_df.first_ok + g_df.ha[0] : 1));
        for (int i = 0; i < 8; ++i) printf(" %d:%lld", i, g_df.ha[i]);
    }
    if (gen > 1 && !g_df.on) printf("\nsecond half of the generated tokens: %.2f ms per token, %.1f misses per token", gen_ms / (gen - gen / 2), (double)gen_miss / (gen - gen / 2));
    if (z_n) printf(" (%lld tokens without a miss: %.2f ms)", z_n, z_ms / z_n);
    printf("\ncache: %lld misses of %lld uses\n", misses(), uses());
    if (hot) for (Q4* m : M) hot_save(*m);
    if (g_peek) {
        printf("peek: %lld expert uses, %lld of them cache misses\n", pk_all, pk_miss);
        for (int a = 0; a < 2; ++a) for (int k = 0; k < 4; ++k)
            printf("  %d layer(s) early, top %d predicted: %.1f%% of all picks, %.1f%% of the misses\n", a + 1, PEEK_P[k],
                   100.0 * pk_hit_all[a][k] / pk_all, 100.0 * pk_hit_miss[a][k] / (pk_miss ? pk_miss : 1));
    }
    if (g_exit) {
        printf("early exit test over %lld tokens:\n", ex_n);
        for (int k = 1; k < 8; ++k) printf("  head after layer %d agrees with the final token: %.1f%%\n", 6 * k, 100.0 * ex_ok[k] / (ex_n ? ex_n : 1));
    }
    if (g_picks) {
        printf("experts in multi token passes: %lld distinct of %lld picks (%.0f%%); by pass size:", g_uniq, g_picks, 100.0 * g_uniq / g_picks);
        for (int T = 2; T <= Q4_TB; ++T) if (g_picks_by[T]) printf(" %d:%.0f%%", T, 100.0 * g_uniq_by[T] / g_picks_by[T]);
        printf("\n");
    }
    printf("PLE row lookups: %.3f ms per token so far\n", g_t_ple / M[0]->toks.size());
    for (Q4* m : M) printf("device %d: %lld misses in %lld miss events, fills %.3f ms per miss, sync after a miss %.3f ms per event\n", m->device, m->miss, m->n_ev,
                           m->t_fill / (m->miss ? m->miss : 1), m->t_det / (m->n_ev ? m->n_ev : 1));
    // warm replay: the same tokens again from a clean state, every expert already in the cache
    std::vector<int> seq = M[0]->toks, all = seq;
    if (seq.size() > 64) seq.resize(64);
    for (int rep = 0; rep < 2; ++rep) {
        reset_all(M);
        long long m0 = misses();
        double a = secs();
        for (int tk : seq) step(M, tk, true, nullptr);
        double ms = (secs() - a) * 1e3 / seq.size();
        printf("warm replay %d: %.2f ms per token (%.1f tok/s), %lld misses\n", rep, ms, 1e3 / ms, misses() - m0);
    }
    top("after replay:");
    for (int rep = 0; rep < 2; ++rep) {   // the same tokens in passes of 8 (teacher forced), last token alone: must give the same distribution
        reset_all(M);
        const int n = (int)seq.size() - 1;
        long long m0 = misses();
        double a = secs();
        for (int i = 0; i < n; i += Q4_TB) step_batch(M, seq.data() + i, std::min(Q4_TB, n - i), false, nullptr);
        double ms = (secs() - a) * 1e3 / (n ? n : 1);
        step(M, seq.back(), true, nullptr);
        printf("batched replay %d: %.2f ms per token (%.1f tok/s), %lld misses\n", rep, ms, 1e3 / ms, misses() - m0);
        top("after batched replay:");
    }
    if (draft_test && gen > 16) {
        // the generated text again, 8 tokens per pass, with the true next tokens as drafts: bad = 0 perfect drafts,
        // bad = 4 the 4th draft of every pass is wrong (so 4 tokens are kept and the pass is partly undone)
        const int np = (int)ids.size();
        for (int bad = 0; bad <= 4; bad += 4) {
            reset_all(M);
            for (int i = 0; i < np - 1; i += Q4_TB) step_batch(M, ids.data() + i, std::min(Q4_TB, np - 1 - i), false, nullptr);
            step(M, ids.back(), true, nullptr);
            int i = np, wrong = 0, passes = 0, out[Q4_TB], pass[Q4_TB];
            long long m0 = misses();
            double a = secs();
            while (i + Q4_TB < (int)all.size()) {
                for (int k = 0; k < Q4_TB; ++k) pass[k] = all[i + k];
                if (bad) pass[bad] = pass[bad] == 198 ? 271 : 198;
                const int keep = step_batch(M, pass, Q4_TB, true, nullptr, out);
                if (keep != (bad ? bad : Q4_TB) || out[keep - 1] != all[i + keep]) ++wrong;
                i += keep; ++passes;
            }
            const double ms = (secs() - a) * 1e3;
            printf("draft test, %s: %d tokens in %d passes, %.2f ms per token (%.1f tok/s), %d passes with an unexpected result, %lld misses\n",
                   bad ? "4th draft of each pass wrong" : "perfect drafts", i - np, passes, ms / (i - np), (i - np) * 1e3 / ms, wrong, misses() - m0);
        }
    }
    return 0;
}
#else
// ---------------------------------------------------------------- DLL: the spw_* calls of the spillway runtime
#define SPW_API extern "C" __declspec(dllexport)
typedef int (*spw_token_cb)(int token, void* user);
static const int TOPK = 64;
struct SampleCfg { float temp, top_p, min_p; int top_k; };
struct Eng {
    std::vector<Q4*> M;
    std::vector<float> lg;
    std::vector<int> ck_toks[2];
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    int spec = 0, spec_minm = 4, spec_mink = 3, store_minm = 6;
    std::vector<int> store; std::vector<uint32_t> sidx;
    long long st_bursts = 0, st_drafted = 0, st_accepted = 0, st_singles = 0, st_sbursts = 0, st_sdrafted = 0, st_saccepted = 0, st_mb = 0, st_md = 0, st_ma = 0;
    bool hot = false;
};
static std::string g_err;
SPW_API const char* spw_last_error() { return g_err.c_str(); }
SPW_API void* spw_open(const char* path, int ctx, int device) {
    auto envs = [](const char* n, const char* d) { const char* v = getenv(n); return std::string(v && *v ? v : d); };
    std::string sd = envs("SPW_Q4_DEVICES", device >= 0 ? std::to_string(device).c_str() : "1,0");   // the plan wins over the device argument
    std::string ss = envs("SPW_Q4_SLOTS", sd.find(',') == std::string::npos ? "5500" : "6600,5200");
    std::vector<int> devs = int_list(&sd[0]), slots = int_list(&ss[0]);
    const int split = atoi(envs("SPW_Q4_SPLIT", "24").c_str());
    const bool pin = envs("SPW_Q4_PIN", "1") != "0";
    if (devs.empty() || devs.size() > 2 || slots.empty() || split < 2 || split >= NL) { g_err = "bad SPW_Q4_DEVICES, SPW_Q4_SLOTS or SPW_Q4_SPLIT"; return nullptr; }
    std::string p = path;
    const size_t cut = p.find_last_of("\\/");
    g_dir = cut == std::string::npos ? "" : p.substr(0, cut + 1);
    Eng* e = new Eng;
    e->hot = envs("SPW_Q4_HOT", "1") != "0";
    e->lg.resize(NVOC);
    for (size_t d = 0; d < devs.size(); ++d) {
        if (d == 0) cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        CK(cudaSetDevice(devs[d]));
        Q4* m = new Q4;
        m->device = devs[d];
        m->la = d == 0 ? 0 : split; m->lb = devs.size() == 1 || d == 1 ? NL : split;
        if (!load(*m, path, slots[d < slots.size() ? d : slots.size() - 1], pin, d ? e->M[0] : nullptr)) { g_err = "cannot load the manifest (run tools\\q4_manifest.py)"; return nullptr; }
        build_graphs(*m, 1);
        if (e->hot) hot_load(*m);
        e->M.push_back(m);
    }
    { std::string dfm = envs("SPW_Q4_DFLASH", "");                          // DFlash2 drafter manifest, optional
      if (!dfm.empty() && !g_df.on) { CK(cudaSetDevice(e->M.back()->device)); if (df_load(*e->M.back(), dfm.c_str())) { df_build(*e->M.back()); df_prebuild(e->M); } } }
    CK(cudaSetDevice(e->M[0]->device));
    if (!g_ple.rows) { CK(cudaMallocHost(&g_ple.rows, Q4_TB * 16 * 90)); g_ple.start(); }
    fflush(stdout);
    return e;
}
SPW_API int spw_info(void* h, char* buf, int n) {
    Eng& e = *(Eng*)h;
    std::string names;
    for (Q4* m : e.M) { cudaDeviceProp p; cudaGetDeviceProperties(&p, m->device); names += (names.empty() ? "" : " + ") + std::string(p.name); }
    return snprintf(buf, n, "{\"arch\":\"qwen4exp\",\"device\":%d,\"device_name\":\"%s\",\"ctx\":%d,\"n_vocab\":%d,\"layers\":%d,\"weights_gib\":%.1f,\"devices\":%d,\"pos\":%d}",
                    e.M[0]->device, names.c_str(), CTX, NVOC, NL, 82.8, (int)e.M.size(), (int)e.M[0]->toks.size());
}
SPW_API int spw_reset(void* h) { reset_all(((Eng*)h)->M); return 0; }
SPW_API int spw_pos(void* h) { return (int)((Eng*)h)->M[0]->toks.size(); }
SPW_API int spw_feed(void* h, const int* ids, int n, int want_logits) {
    Eng& e = *(Eng*)h;
    if (n <= 0) return 0;
    if ((int)e.M[0]->toks.size() + n > CTX) { g_err = "context full"; return -1; }
    const int nb = want_logits ? n - 1 : n;                                    // the last token alone when its logits are wanted
    for (int i = 0; i < nb; i += Q4_TB) step_batch(e.M, ids + i, std::min(Q4_TB, nb - i), false, nullptr);
    if (want_logits) step(e.M, ids[n - 1], true, nullptr);
    return 0;
}
SPW_API void spw_set_batch(void*, int) {}
// the k largest logits of token row t of the last pass, descending (ties to the lower id)
static int topk_row(Eng& e, int t, int k, float* v, int* id) {
    Q4& mh = *e.M.back();
    CK(cudaSetDevice(mh.device));
    CK(cudaMemcpy(e.lg.data(), Q4_XT(mh.logits, t), (size_t)NVOC * 4, cudaMemcpyDeviceToHost));
    k = std::min(k, TOPK);
    int n = 0;
    for (int i = 0; i < NVOC; ++i) {
        const float x = e.lg[i];
        if (n == k && !(x > v[k - 1])) continue;
        int j = n < k ? n++ : k - 1;
        for (; j > 0 && x > v[j - 1]; --j) { v[j] = v[j - 1]; id[j] = id[j - 1]; }
        v[j] = x; id[j] = i;
    }
    return n;
}
SPW_API int spw_topk(void* h, float* vals, int* ids, int k) { return topk_row(*(Eng*)h, 0, k, vals, ids); }
SPW_API int spw_logits(void* h, float* out) {
    Eng& e = *(Eng*)h; Q4& mh = *e.M.back();
    CK(cudaSetDevice(mh.device));
    CK(cudaMemcpy(out, mh.logits, (size_t)NVOC * 4, cudaMemcpyDeviceToHost));
    return NVOC;
}
static double rnd(Eng& e) { e.rng ^= e.rng << 13; e.rng ^= e.rng >> 7; e.rng ^= e.rng << 17; return (double)(e.rng >> 11) / 9007199254740992.0; }
// the token after row t of the last pass: greedy from the GPU argmax, otherwise sampled like the Qwen3.6 engine does
static int pick(Eng& e, int t, const SampleCfg& c) {
    if (c.temp <= 0.f || c.top_k == 1) return e.M.back()->h_ctl[8 + t];
    float v[TOPK]; int id[TOPK];
    const int k = topk_row(e, t, c.top_k <= 0 ? TOPK : std::min(c.top_k, TOPK), v, id);
    double p[TOPK], sum = 0;
    for (int i = 0; i < k; ++i) { p[i] = exp((double)(v[i] - v[0]) / c.temp); sum += p[i]; }
    int kk = k;
    if (c.min_p > 0.f) for (int i = 1; i < kk; ++i) if (p[i] < c.min_p * p[0]) { kk = i; break; }
    if (c.top_p < 1.f) { double acc = 0; for (int i = 0; i < kk; ++i) { acc += p[i] / sum; if (acc >= c.top_p) { kk = i + 1; break; } } }
    double tot = 0; for (int i = 0; i < kk; ++i) tot += p[i];
    double r = rnd(e) * tot;
    for (int i = 0; i < kk; ++i) { r -= p[i]; if (r <= 0) return id[i]; }
    return id[kk - 1];
}
// ---- drafts: text being repeated from the context, or from the store of earlier outputs (same rules as engine\burst.inc)
static int find_draft(const std::vector<int>& h, int next, int minm, int maxk, int* d, int* mlen) {
    int N = (int)h.size(), best = 0, bp = -1;
    for (int p = N - 2; p >= minm - 1; --p) {
        if (h[p] != next) continue;
        int m = 1;
        while (m < 48 && p - m >= 0 && h[p - m] == h[N - m]) ++m;
        if (m > best) { best = m; bp = p; if (m >= 48) break; }
    }
    *mlen = best;
    if (best < minm) return 0;
    int k = 0;
    for (int q = bp + 1; q < N && k < maxk; ++q) d[k++] = h[q];
    return k;
}
static const uint32_t STORE_SLOTS = 1u << 22;
static const size_t STORE_MAX = 8u << 20;
static inline uint32_t store_hash(int a, int b, int c, int d) {
    uint64_t h = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull;
    h = (h ^ (uint32_t)b) * 0xC2B2AE3D27D4EB4Full;
    h = (h ^ (uint32_t)c) * 0x165667B19E3779F9ull;
    h = (h ^ (uint32_t)d) * 0x9E3779B97F4A7C15ull;
    return (uint32_t)(h >> 42) & (STORE_SLOTS - 1);
}
static void store_index(Eng& e, size_t from) {
    if (e.sidx.empty()) e.sidx.assign((size_t)STORE_SLOTS * 2, 0);
    const std::vector<int>& s = e.store;
    for (size_t p = std::max<size_t>(from, 3); p < s.size(); ++p) {
        if (s[p] < 0 || s[p - 1] < 0 || s[p - 2] < 0 || s[p - 3] < 0) continue;
        uint32_t* slot = &e.sidx[(size_t)store_hash(s[p - 3], s[p - 2], s[p - 1], s[p]) * 2];
        if (slot[0] == (uint32_t)p + 1) continue;
        slot[1] = slot[0]; slot[0] = (uint32_t)p + 1;
    }
}
static int find_store(Eng& e, const std::vector<int>& h, int next, int minm, int maxk, int* d, int* mlen) {
    *mlen = 0;
    const int N = (int)h.size();
    if (e.store.empty() || e.sidx.empty() || N < 3) return 0;
    const std::vector<int>& s = e.store;
    const uint32_t* slot = &e.sidx[(size_t)store_hash(h[N - 3], h[N - 2], h[N - 1], next) * 2];
    int best = 0, bp = -1;
    for (int c = 0; c < 2; ++c) {
        if (!slot[c]) continue;
        const int p = (int)slot[c] - 1;
        if (p >= (int)s.size() || s[p] != next) continue;
        int m = 1;
        while (m < 48 && m <= N && p - m >= 0 && s[p - m] == h[N - m]) ++m;
        if (m > best) { best = m; bp = p; }
    }
    *mlen = best;
    if (best < minm) return 0;
    int k = 0;
    for (size_t q = (size_t)bp + 1; q < s.size() && k < maxk && s[q] >= 0; ++q) d[k++] = s[q];
    return k;
}
SPW_API int spw_store_add(void* h, const int* toks, int n) {
    Eng& e = *(Eng*)h;
    if (n <= 0) return (int)e.store.size();
    if (e.store.size() + (size_t)n + 1 > STORE_MAX) {
        size_t cut = e.store.size() / 2;
        while (cut < e.store.size() && e.store[cut] >= 0) ++cut;
        e.store.erase(e.store.begin(), e.store.begin() + std::min(cut + 1, e.store.size()));
        std::fill(e.sidx.begin(), e.sidx.end(), 0u);
        store_index(e, 0);
    }
    const size_t from = e.store.size();
    e.store.insert(e.store.end(), toks, toks + n);
    e.store.push_back(-1);
    store_index(e, from);
    return (int)e.store.size();
}
SPW_API void spw_store_clear(void* h) { Eng& e = *(Eng*)h; e.store.clear(); std::fill(e.sidx.begin(), e.sidx.end(), 0u); }
SPW_API void spw_store_stats(void* h, long long* out, int min_match) {
    Eng& e = *(Eng*)h;
    if (min_match > 0) e.store_minm = min_match;
    out[0] = e.st_sbursts; out[1] = e.st_sdrafted; out[2] = e.st_saccepted; out[3] = (long long)e.store.size();
}
SPW_API void spw_set_spec(void* h, int mode, int min_match) { Eng& e = *(Eng*)h; e.spec = mode; if (min_match > 0) e.spec_minm = min_match; }
SPW_API void spw_spec_stats(void* h, long long* out) {
    Eng& e = *(Eng*)h;
    out[0] = e.st_bursts; out[1] = e.st_drafted; out[2] = e.st_accepted; out[3] = e.st_singles; out[4] = e.st_mb; out[5] = e.st_md; out[6] = e.st_ma; out[7] = 0;
}
SPW_API int spw_has_mtp(void*) { return g_df.on ? 1 : 0; }             // the learned drafter plays the MTP role
// Generate up to n_max tokens after a feed with logits. The last token written to out has been picked but not run through
// the model. With drafts on, a pass carries [pending token, drafts]; drafts are kept while the model picks the same token.
SPW_API int spw_generate(void* h, int n_max, float temp, int top_k, float top_p, float min_p, unsigned long long seed,
                         const int* stop, int n_stop, int* out, spw_token_cb cb, void* user) {
    Eng& e = *(Eng*)h;
    std::vector<Q4*>& M = e.M;
    if (seed) e.rng = seed * 0x9E3779B97F4A7C15ull | 1;
    const SampleCfg c{temp, top_p, min_p, top_k};
    auto is_stop = [&](int t) { for (int i = 0; i < n_stop; ++i) if (stop[i] == t) return true; return false; };
    int next = pick(e, 0, c);
    int n = 0, kcap = Q4_TB - 1, minm = e.spec_minm, d[Q4_TB], pass[Q4_TB];
    double ema = 0.6;
    while (true) {
        out[n++] = next;
        bool stopped = is_stop(next);
        if (cb && cb(next, user)) stopped = true;
        if (stopped || n >= n_max) break;
        const int pos = (int)M[0]->toks.size();
        if (pos + 1 > CTX) { g_err = "context full"; break; }
        const int room = std::min(std::min(Q4_TB - 1, CTX - pos - 1), n_max - n);
        int mlen = 0, k = 0;
        bool from_store = false;
        if ((e.spec & 1) && room >= e.spec_mink) {
            k = find_draft(M[0]->toks, next, minm, std::min(kcap, room), d, &mlen);
            if (k < e.spec_mink && !e.store.empty()) {
                k = find_store(e, M[0]->toks, next, std::max(minm, e.store_minm), std::min(kcap, room), d, &mlen);
                from_store = k >= e.spec_mink;
            }
        }
        bool from_df = false;
        if (k < e.spec_mink && (e.spec & 2) && g_df.on && room >= 1) {          // nothing to copy: ask the learned drafter
            k = std::min(df_draft(M, next, d), room);
            from_df = k >= 1; from_store = false;
        }
        for (int i = 0; i < k; ++i) if (is_stop(d[i])) { k = i; break; }       // a stop token is never run as a draft
        if (k < (from_df ? 1 : e.spec_mink)) {                                                 // plain step
            step(M, next, true, nullptr);
            next = pick(e, 0, c);
            e.st_singles++;
            continue;
        }
        pass[0] = next;
        for (int i = 0; i < k; ++i) pass[1 + i] = d[i];
        pass_run(M, pass, k + 1, true, nullptr);
        int acc = 0, corr = -1;
        for (; acc < k; ++acc) { const int s = pick(e, acc, c); if (s != d[acc]) { corr = s; break; } }
        if (from_df) { e.st_mb++; e.st_md += k; e.st_ma += acc; }
        else if (from_store) { e.st_sbursts++; e.st_sdrafted += k; e.st_saccepted += acc; }
        else { e.st_bursts++; e.st_drafted += k; e.st_accepted += acc; }
        int keep = 0; bool done = false;                                       // keep = drafts that stay run through the model
        for (int i = 0; i < acc; ++i) {
            out[n++] = d[i];
            bool st = false;
            if (cb && cb(d[i], user)) st = true;
            if (st || n >= n_max) { done = true; keep = i; break; }
            keep = i + 1;
        }
        pass_commit(M, pass, k + 1, keep + 1);
        if (!from_df) ema = 0.7 * ema + 0.3 * ((double)acc / k);
        if (from_df) {} else if (acc == k) kcap = Q4_TB - 1; else kcap = std::max(e.spec_mink, std::min(kcap, 2 * acc + 2));
        if (ema < 0.3 && minm < 16) ++minm; else if (ema > 0.6 && minm > e.spec_minm) --minm;
        if (done) break;
        next = acc == k ? pick(e, k, c) : corr;
    }
    return n;
}
// Checkpoints: delta net state, conv and PLE history rows and the token list (attention entries below the position stay valid)
SPW_API int spw_checkpoint(void* h, int slot) {
    Eng& e = *(Eng*)h;
    if (slot < 0 || slot > 1) { g_err = "checkpoint slot must be 0 or 1"; return -1; }
    for (Q4* m : e.M) {
        CK(cudaSetDevice(m->device));
        for (int il = m->la; il < m->lb; ++il) {
            Layer& l = m->L[il];
            if (!l.recr) continue;
            if (!l.ckS[slot]) { CK(cudaMalloc(&l.ckS[slot], 48ull * 128 * 128 * 4)); CK(cudaMalloc(&l.ckc[slot], 3ull * HD * 4)); }
            CK(cudaMemcpy(l.ckS[slot], m->par ? l.S2 : l.S, 48ull * 128 * 128 * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(l.ckc[slot], l.conv + (size_t)m->kprev * HD, 3ull * HD * 4, cudaMemcpyDeviceToDevice));
        }
        if (!m->ckp[slot]) CK(cudaMalloc(&m->ckp[slot], 9ull * HD * 4));
        CK(cudaMemcpy(m->ckp[slot], m->ple_hist + (size_t)m->kprev * HD, 9ull * HD * 4, cudaMemcpyDeviceToDevice));
    }
    e.ck_toks[slot] = e.M[0]->toks;
    return 0;
}
SPW_API int spw_restore(void* h, int slot) {
    Eng& e = *(Eng*)h;
    if (slot < 0 || slot > 1 || !e.M[0]->ckp[slot]) { g_err = "no such checkpoint"; return -1; }
    for (Q4* m : e.M) {
        CK(cudaSetDevice(m->device));
        for (int il = m->la; il < m->lb; ++il) {
            Layer& l = m->L[il];
            if (!l.recr) continue;
            CK(cudaMemcpy(l.S, l.ckS[slot], 48ull * 128 * 128 * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(l.conv, l.ckc[slot], 3ull * HD * 4, cudaMemcpyDeviceToDevice));
        }
        CK(cudaMemcpy(m->ple_hist, m->ckp[slot], 9ull * HD * 4, cudaMemcpyDeviceToDevice));
        m->par = 0; m->kprev = 0; m->toks = e.ck_toks[slot];
    }
    return 0;
}
SPW_API void spw_close(void* h) {
    Eng* e = (Eng*)h;
    if (!e) return;
    for (Q4* m : e->M) { cudaSetDevice(m->device); if (e->hot) hot_save(*m); cudaStreamSynchronize(m->s); }
    for (Q4* m : e->M) { cudaSetDevice(m->device); cudaDeviceReset(); }
    g_ple.rows = nullptr; g_df = DF();
    delete e;
}
#endif

