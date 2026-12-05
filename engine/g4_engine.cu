// Spillway native engine for the gemma4 family with experts (Gemma 4 26B A4B), step 4: token batches and the
// assistant draft head. A pass takes 1 to 4 tokens at consecutive positions and reads every dense weight once for all
// of them. A cycle is: the draft head proposes ND tokens, one pass checks them, a small kernel keeps the agreeing
// prefix. The whole cycle is one captured graph; no token leaves the card.
// Step 5: attention is spread over the card (one block per head and 64 positions, all tokens of the pass served from
// one read of the cache), so long contexts cost little; graphs are captured again when the context outgrows their cap.
// Not here yet: fast prompt processing (batches of 4 only), sampling other than greedy, text in and out, a server.
// Checked against tools/g4_ref.py and tools/g4_draft_ref.py. Math: project docs milestone 35 and 37.
// Earlier versions: engine/backup_m3/g4_engine_step1.cu (plain), _step2.cu, _step3.cu (fused, one token).
// Weights: Q4_K (repacked to 152 byte blocks at load), Q6_K, Q8_0, Q5_0, Q4_0 and F32 as stored.
// usage: g4_engine MANIFEST --ids a,b,c [--gen N] [--dump FILE] [--bench N] [--draft MANIFEST] [--nd 0,1,2,3]
//                  [--doff 0|1] [--ddump FILE] [--device D]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <array>
#include <chrono>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
static const int T_F32 = 0, T_Q40 = 2, T_Q50 = 6, T_Q80 = 8, T_Q4K = 12, T_Q6K = 14, B4 = 152, B6 = 210, B8 = 34, B5 = 22, B0 = 18, MAXB = 4;
// control block on the card: [0..3] tokens of the batch, [4] position of slot 0, [5] tokens emitted, [6] batch row whose
// final hidden state feeds the draft head, [8..11] the model's pick after each slot, [12] cycles, [13] drafts kept
// [14] first position the window blocks' caches still hold (they slide)
enum { C_TOK = 0, C_POS = 4, C_CNT = 5, C_HIDX = 6, C_OUT = 8, C_CYC = 12, C_ACC = 13, C_WBASE = 14 };

#ifdef _WIN32
#define SPW_API extern "C" __declspec(dllexport)
#else
#define SPW_API extern "C" __attribute__((visibility("default")))
#endif
static const int TOPK = 64;
typedef int (*spw_token_cb)(int token, void* user);
// library mode: the calls post one command at a time to the engine thread
enum { OP_FEED = 1, OP_GEN, OP_LOGITS, OP_SETPOS, OP_SPEC, OP_STATS, OP_CLOSE };
struct Cmd { int op = 0; const int* ids = nullptr; int n = 0, want = 0; float temp = 0, top_p = 1, min_p = 0; int top_k = 0; unsigned long long seed = 0;
             const int* stop = nullptr; int n_stop = 0; int* out = nullptr; spw_token_cb cb = nullptr; void* user = nullptr; float* fout = nullptr;
             long long* lout = nullptr; int a = 0, ret = 0; };
struct Server { std::mutex m; std::condition_variable cv; Cmd* cur = nullptr; bool done = false, ready = false, failed = false; std::thread th;
                std::vector<std::string> args; std::string info; int ctx = 0, n_vocab = 0, pos = 0, has_mtp = 0, ck[4] = {0, 0, 0, 0};
                float topv[TOPK]; int topi[TOPK]; };
static std::string g_err;

struct Ten { std::string kind; int type = -1, rows = 0, cols = 0, ne = 1; size_t off = 0, nbytes = 0; uint8_t* d = nullptr; const float* f() const { return (const float*)d; } };
static std::map<std::string, Ten> TT;
static std::map<std::string, double> KV;

static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) { if (!m) u = s << 31; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; u = (s << 31) | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) u = (s << 31) | 0x7F800000 | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static void scale_min(int j, const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static cudaStream_t g_st = 0;

// ---------------------------------------------------------------- one lane's share of one weight row, for NT tokens
// x holds the tokens' inputs xs floats apart; sx their input sums ss floats apart. acc gets one partial sum per token.
template <int NT> __device__ __forceinline__ void row_q4k(const uint8_t* rp, const float* x, int xs, const float* sx, int ss, int NB, int lane, float* acc) {
    const int k = lane >> 3, i0 = (lane & 7) * 4;
    float mac[NT];
    for (int t = 0; t < NT; t++) { acc[t] = 0.f; mac[t] = 0.f; }
    for (int b = 0; b < NB; b++) {
        const uint8_t* bp = rp + (size_t)b * B4;
        const uint32_t w = *(const uint32_t*)(bp + lane * 4);
        const float d = *(const float*)(bp + 144);
        const float s0 = d * bp[128 + 2 * k], s1 = d * bp[129 + 2 * k];
        const float* xt = x + b * 256 + k * 64 + i0;
        for (int j = 0; j < 4; j++) {
            const uint32_t q = (w >> (8 * j)) & 255; const float w0 = s0 * (q & 15), w1 = s1 * (q >> 4);
            for (int t = 0; t < NT; t++) acc[t] += w0 * xt[t * xs + j] + w1 * xt[t * xs + 32 + j];
        }
        if (lane < 8) { const float mm = *(const float*)(bp + 148) * bp[136 + lane]; for (int t = 0; t < NT; t++) mac[t] += mm * sx[t * ss + b * 8 + lane]; }
    }
    for (int t = 0; t < NT; t++) acc[t] -= mac[t];
}
template <int NT> __device__ __forceinline__ void row_q6k(const uint8_t* rp, const float* x, int xs, const float* sx16, int ss, int NB, int lane, float* acc) {
    const int is = lane >> 4;
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int b = 0; b < NB; b++) {
        const uint8_t* bp = rp + (size_t)b * B6;
        const float d = __half2float(*(const __half*)(bp + 208));
        const int8_t* sc = (const int8_t*)(bp + 192);
        const float* xt = x + b * 256 + lane;
        for (int hf = 0; hf < 2; hf++) {
            const uint32_t a = bp[hf * 64 + lane], c = bp[hf * 64 + 32 + lane], h = bp[128 + hf * 32 + lane];
            const int8_t* s = sc + hf * 8 + is;
            const float w0 = d * s[0] * (float)((a & 15) | ((h & 3) << 4)), w1 = d * s[2] * (float)((c & 15) | (((h >> 2) & 3) << 4));
            const float w2 = d * s[4] * (float)((a >> 4) | (((h >> 4) & 3) << 4)), w3 = d * s[6] * (float)((c >> 4) | (((h >> 6) & 3) << 4));
            for (int t = 0; t < NT; t++) { const float* y = xt + t * xs + hf * 128; acc[t] += w0 * y[0] + w1 * y[32] + w2 * y[64] + w3 * y[96]; }
        }
        if (lane < 16) { const float mm = 32.f * d * sc[lane]; for (int t = 0; t < NT; t++) acc[t] -= mm * sx16[t * ss + b * 16 + lane]; }
    }
}
// blocks of 32 values: kind 0 Q8_0, 1 Q5_0, 2 Q4_0, 3 F32
template <int NT, int KIND> __device__ __forceinline__ void row_b32(const uint8_t* rp, const float* x, int xs, int NB, int lane, float* acc) {
    for (int t = 0; t < NT; t++) acc[t] = 0.f;
    for (int b = 0; b < NB; b++) {
        float w;
        if (KIND == 0) { const uint8_t* bp = rp + (size_t)b * B8; w = __half2float(*(const __half*)bp) * (float)(int8_t)bp[2 + lane]; }
        else if (KIND == 1) {
            const uint8_t* bp = rp + (size_t)b * B5;
            const uint32_t qh = bp[2] | (bp[3] << 8) | (bp[4] << 16) | ((uint32_t)bp[5] << 24), qs = bp[6 + (lane & 15)];
            w = __half2float(*(const __half*)bp) * (float)((int)((lane < 16 ? (qs & 15) : (qs >> 4)) | (((qh >> lane) & 1) << 4)) - 16);
        } else if (KIND == 2) {
            const uint8_t* bp = rp + (size_t)b * B0; const uint32_t qs = bp[2 + (lane & 15)];
            w = __half2float(*(const __half*)bp) * (float)((int)(lane < 16 ? (qs & 15) : (qs >> 4)) - 8);
        } else w = ((const float*)rp)[b * 32 + lane];
        for (int t = 0; t < NT; t++) acc[t] += w * x[t * xs + b * 32 + lane];
    }
}
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.f + tanhf(0.79788456080286535588f * x * (1.f + 0.044715f * x * x))); }

// ---------------------------------------------------------------- matrix launches: one warp per output row
// A launch covers up to four segments.
// mode 0: y[t][r] = W[r] x[t] for the NT tokens of the pass.   mode 1: y[t][r] = gelu(W[r] x[t]) * (W2[r] x[t]).
// mode 2: that pair inside each token's selected experts of a 3D tensor; y is [token][slot][FE].
// mode 3: y[token][r] = sum over the token's experts of wts * (W[expert][r] . x[token][slot]).
struct Seg { const uint8_t* W; const uint8_t* W2; const float* x; const float* s32; const float* s16; float* y; const int* sel; const float* wts;
             int R0, R, NB, type, mode, FE, NU, xs, ss32, ss16, ys, rows; size_t rb; };
struct Job { Seg s[4]; int n, total; };
template <int NT> __device__ __forceinline__ void row_any(const Seg& S, const uint8_t* rp, const float* x, const float* s32, const float* s16, int lane, float* acc) {
    switch (S.type) {
        case T_Q4K: row_q4k<NT>(rp, x, S.xs, s32, S.ss32, S.NB, lane, acc); break;
        case T_Q6K: row_q6k<NT>(rp, x, S.xs, s16, S.ss16, S.NB, lane, acc); break;
        case T_Q80: row_b32<NT, 0>(rp, x, S.xs, S.NB, lane, acc); break;
        case T_Q50: row_b32<NT, 1>(rp, x, S.xs, S.NB, lane, acc); break;
        case T_Q40: row_b32<NT, 2>(rp, x, S.xs, S.NB, lane, acc); break;
        default:    row_b32<NT, 3>(rp, x, S.xs, S.NB, lane, acc); break;
    }
}
template <int NT> __global__ void k_multi(const Job J) {
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (g >= J.total) return;
    int si = 0;
    while (si + 1 < J.n && g >= J.s[si + 1].R0) si++;
    const Seg& S = J.s[si];
    const int r = g - S.R0;
    if (S.mode == 0) {
        float a[NT]; row_any<NT>(S, S.W + (size_t)r * S.rb, S.x, S.s32, S.s16, lane, a);
        for (int t = 0; t < NT; t++) { const float v = wsum(a[t]); if (lane == 0) S.y[(size_t)t * S.ys + r] = v; }
    } else if (S.mode == 1) {
        float a[NT], b[NT];
        row_any<NT>(S, S.W + (size_t)r * S.rb, S.x, S.s32, S.s16, lane, a); row_any<NT>(S, S.W2 + (size_t)r * S.rb, S.x, S.s32, S.s16, lane, b);
        for (int t = 0; t < NT; t++) { const float va = wsum(a[t]), vb = wsum(b[t]); if (lane == 0) S.y[(size_t)t * S.ys + r] = gelu(va) * vb; }
    } else if (S.mode == 2) {
        const int per = S.NU * S.FE, tk = r / per, rem = r - tk * per, e = rem / S.FE, j = rem - e * S.FE;
        const uint8_t* base = S.W + (size_t)S.sel[tk * S.NU + e] * 2 * S.FE * S.rb;
        const float* x = S.x + (size_t)tk * S.xs;
        float a, b;
        row_any<1>(S, base + (size_t)j * S.rb, x, S.s32 + tk * S.ss32, S.s16 + tk * S.ss16, lane, &a);
        row_any<1>(S, base + (size_t)(S.FE + j) * S.rb, x, S.s32 + tk * S.ss32, S.s16 + tk * S.ss16, lane, &b);
        a = wsum(a); b = wsum(b);
        if (lane == 0) S.y[r] = gelu(a) * b;
    } else {
        const int tk = r / S.rows, rr = r - tk * S.rows;
        float v = 0.f;
        for (int e = 0; e < S.NU; e++) {
            float a; const int slot = tk * S.NU + e;
            row_any<1>(S, S.W + ((size_t)S.sel[slot] * S.rows + rr) * S.rb, S.x + (size_t)slot * S.FE, nullptr, nullptr, lane, &a);
            v += S.wts[slot] * a;
        }
        v = wsum(v);
        if (lane == 0) S.y[(size_t)tk * S.ys + rr] = v;
    }
}

// ---------------------------------------------------------------- embedding rows (Q6_K)
__device__ __forceinline__ float q6k_at(const uint8_t* row, int i) {
    const int b = i >> 8, r = i & 255, hf = r >> 7, rr = r & 127, qd = rr >> 5, l = rr & 31;
    const uint8_t* bp = row + (size_t)b * B6;
    const uint32_t a = bp[hf * 64 + l], c = bp[hf * 64 + 32 + l], h = bp[128 + hf * 32 + l];
    const int q = qd == 0 ? ((a & 15) | ((h & 3) << 4)) : qd == 1 ? ((c & 15) | (((h >> 2) & 3) << 4))
                : qd == 2 ? ((a >> 4) | (((h >> 4) & 3) << 4)) : ((c >> 4) | (((h >> 6) & 3) << 4));
    return __half2float(*(const __half*)(bp + 208)) * (float)((const int8_t*)(bp + 192))[hf * 8 + (l >> 4) + 2 * qd] * (float)(q - 32);
}
__global__ void k_embed(const uint8_t* W, const int* ctl, int E, float scale, float* x, int B) {       // x is [B][E]
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * E) return;
    const int t = i / E, j = i - t * E;
    x[i] = scale * q6k_at(W + (size_t)ctl[C_TOK + t] * (E / 256) * B6, j);
}
// draft head input: [embedding of the token in batch slot k, scaled | hidden state]. The state is the main model's
// final hidden state of row ctl[C_HIDX] for the first draft step and the head's own projected state after that.
__global__ void k_dpre(const uint8_t* W, const int* ctl, int E, float scale, const float* hmain, const float* hprev, float* xh, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * E) return;
    if (i < E) xh[i] = scale * q6k_at(W + (size_t)ctl[C_TOK + k] * (E / 256) * B6, i);
    else xh[i] = k == 0 ? hmain[(size_t)ctl[C_HIDX] * E + (i - E)] : hprev[i - E];
}

// ---------------------------------------------------------------- vector work between matrices: one block per token
__device__ __forceinline__ float bsum(float* red, float v) {            // sum of v over the block
    red[threadIdx.x] = v; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    const float t = red[0]; __syncthreads();
    return t;
}
__device__ __forceinline__ void sums_of(const float* h, int n, float* s32, float* s16) {   // sums of 16 and 32 consecutive values
    __syncthreads();
    for (int g = threadIdx.x; g * 16 < n; g += blockDim.x) { float a = 0; for (int l = 0; l < 16; l++) a += h[g * 16 + l]; s16[g] = a; }
    __syncthreads();
    for (int g = threadIdx.x; g * 32 < n; g += blockDim.x) s32[g] = s16[2 * g] + s16[2 * g + 1];
}
// h = rms(x) * w, with the input sums the K quant kernels need (skipped when s32 is null)
__global__ void k_hnorm(const float* x, const float* w, float* h, float* s32, float* s16, int n, float eps) {
    __shared__ float red[1024];
    x += (size_t)blockIdx.x * n; h += (size_t)blockIdx.x * n;
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    const float inv = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = x[i] * inv * w[i];
    if (s32) sums_of(h, n, s32 + blockIdx.x * (n / 32), s16 + blockIdx.x * (n / 16));
}
// after attention: ao = rms(y) * pan + x, then the three normed copies the feed forward half reads
__global__ void k_vec1(const float* y, const float* x, const float* pan, const float* fnw, const float* gsc, const float* p2w,
                       float* ao, float* h1, float* rin, float* h2, float* a32, float* a16, float* b32, float* b16, int n, float eps, float rs) {
    __shared__ float red[1024];
    const size_t o = (size_t)blockIdx.x * n; const int o32 = blockIdx.x * (n / 32), o16 = blockIdx.x * (n / 16);
    y += o; x += o; ao += o; h1 += o; rin += o; h2 += o;
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += y[i] * y[i];
    const float inv = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = y[i] * inv * pan[i] + x[i]; ao[i] = v; s += v * v; }
    const float inv2 = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = ao[i] * inv2; h1[i] = v * fnw[i]; rin[i] = v * gsc[i] * rs; h2[i] = v * p2w[i]; }
    sums_of(h1, n, a32 + o32, a16 + o16); sums_of(h2, n, b32 + o32, b16 + o16);
}
// after the feed forward half: x = (rms(rms(y1) * w1 + rms(y2) * w2) * w3 + ao) * sc, then the next norm when nw is given
__global__ void k_vec2(float* y1, const float* y2, const float* w1, const float* w2, const float* w3, const float* ao, const float* sc,
                       float* x, const float* nw, float* h, float* s32, float* s16, int n, float eps) {
    __shared__ float red[1024];
    const size_t o = (size_t)blockIdx.x * n;
    y1 += o; y2 += o; ao += o; x += o; h += o;
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += y1[i] * y1[i];
    const float i1 = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += y2[i] * y2[i];
    const float i2 = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float m = y1[i] * i1 * w1[i] + y2[i] * i2 * w2[i]; y1[i] = m; s += m * m; }
    const float i3 = rsqrtf(bsum(red, s) / n + eps), mul = sc ? sc[0] : 1.f;
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = (y1[i] * i3 * w3[i] + ao[i]) * mul; x[i] = v; s += v * v; }
    if (!nw) return;
    const float i4 = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = x[i] * i4 * nw[i];
    sums_of(h, n, s32 + blockIdx.x * (n / 32), s16 + blockIdx.x * (n / 16));
}
// draft head, after attention: ao = rms(y) * pan + cur, h1 = rms(ao) * fnw
__global__ void k_dvec1(const float* y, const float* cur, const float* pan, const float* fnw, float* ao, float* h1, int n, float eps) {
    __shared__ float red[1024];
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += y[i] * y[i];
    const float inv = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = y[i] * inv * pan[i] + cur[i]; ao[i] = v; s += v * v; }
    const float inv2 = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h1[i] = ao[i] * inv2 * fnw[i];
}
// draft head, after the feed forward: cur = (rms(y1) * w + ao) * sc, hn = rms(cur) * nw
__global__ void k_dvec2(const float* y1, const float* w, const float* ao, const float* sc, float* cur, const float* nw, float* hn, int n, float eps) {
    __shared__ float red[1024];
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += y1[i] * y1[i];
    const float inv = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = (y1[i] * inv * w[i] + ao[i]) * sc[0]; cur[i] = v; s += v * v; }
    const float inv2 = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hn[i] = cur[i] * inv2 * nw[i];
}
// router pick, one block per token, one thread per expert: softmax over all experts, the NU largest, their weights
// renormalised and multiplied by the expert's own output scale
__global__ void k_select(const float* lgin, const float* dscale, int* sel, float* wts, int NE, int NU) {
    __shared__ float lg[256], pw[32]; __shared__ int pe[32];
    const int e = threadIdx.x;
    lg[e] = lgin[(size_t)blockIdx.x * NE + e]; __syncthreads();
    float m = -INFINITY; for (int j = 0; j < NE; j++) m = fmaxf(m, lg[j]);
    int rank = 0; for (int j = 0; j < NE; j++) rank += (lg[j] > lg[e] || (lg[j] == lg[e] && j < e)) ? 1 : 0;
    if (rank < NU) { pe[rank] = e; pw[rank] = expf(lg[e] - m); }
    __syncthreads();
    if (e == 0) {
        float all = 0; for (int j = 0; j < NE; j++) all += expf(lg[j] - m);
        float top = 0; for (int j = 0; j < NU; j++) top += pw[j] / all;
        top = fmaxf(top, 6.103515625e-5f);
        for (int j = 0; j < NU; j++) { sel[blockIdx.x * NU + j] = pe[j]; wts[blockIdx.x * NU + j] = pw[j] / all / top * dscale[pe[j]]; }
    }
}

// ---------------------------------------------------------------- attention
// cache entries are single precision, or half precision for the global blocks when asked
__device__ __forceinline__ float kv_get(const void* c, size_t i, int half) { return half ? __half2float(((const __half*)c)[i]) : ((const float*)c)[i]; }
__device__ __forceinline__ void kv_put(void* c, size_t i, float v, int half) { if (half) ((__half*)c)[i] = __float2half(v); else ((float*)c)[i] = v; }
// one key head's (or value head's) rows of a cache as a plain single precision matrix [position][HD]
__global__ void k_kv_unpack(const void* c, int half, int NKV, int g, int HD, float* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const size_t t = i / HD;
    out[i] = kv_get(c, (t * NKV + g) * HD + (i - t * HD), half);
}
// rotation of a normed head held in shared memory: pairs (i, i + HD/2), fac divides the angle when given
__device__ __forceinline__ float rot(const float* val, int d, int HD, int pos, float base, const float* fac) {
    const int half = HD >> 1, i = d < half ? d : d - half;
    float th = (float)pos * powf(base, -2.f * (float)i / (float)HD);
    if (fac) th /= fac[i];
    const float cs = cosf(th), sn = sinf(th);
    return d < half ? val[d] * cs - val[d + half] * sn : val[d - half] * sn + val[d] * cs;
}
// Prep: blocks 0 .. B*NKVB-1 are (token, key head): the key gets RMS norm, weight and rotation and goes to the cache,
// the value gets an RMS norm without a weight (vraw is the key projection in blocks that have no value matrix).
// The blocks after those are (token, query head): RMS norm, weight, rotation, into qr. NKVB is 0 for the draft head.
// dk < 0: tokens of the pass at positions ctl[C_POS] + token. dk >= 0: draft step dk at ctl[C_POS] - 1 + doff + dk.
__global__ void k_prep(const float* qf, const float* kk, const float* vraw, const float* qnw, const float* knw, float* qr, void* Kc, void* Vc,
                       int NH, int NKV, int NKVB, int HD, const int* ctl, float base, const float* fac, float eps, int B, int dk, int doff, int half, int wb) {
    __shared__ float red[512], val[512];
    const int d = threadIdx.x, nk = B * NKVB;
    if ((int)blockIdx.x < nk) {
        const int tk = blockIdx.x / NKV, g = blockIdx.x - tk * NKV, pos = ctl[C_POS] + tk;
        const size_t src = ((size_t)tk * NKV + g) * HD + d, at = ((size_t)(pos - (wb ? ctl[C_WBASE] : 0)) * NKV + g) * HD + d;
        float v = kk[src];
        val[d] = v * rsqrtf(bsum(red, v * v) / HD + eps) * knw[d]; __syncthreads();
        kv_put(Kc, at, rot(val, d, HD, pos, base, fac), half);
        v = vraw[src];
        kv_put(Vc, at, v * rsqrtf(bsum(red, v * v) / HD + eps), half);
    } else {
        const int qb = blockIdx.x - nk, tk = qb / NH, pos = dk < 0 ? ctl[C_POS] + tk : ctl[C_POS] - 1 + doff + dk;
        const float v = qf[(size_t)qb * HD + d];
        val[d] = v * rsqrtf(bsum(red, v * v) / HD + eps) * qnw[d]; __syncthreads();
        qr[(size_t)qb * HD + d] = rot(val, d, HD, pos, base, fac);
    }
}
// Attention over the cache, part 1: one block per (query head, chunk of ATT_T positions), for all B tokens of the pass
// from one read of the keys and values. Token b sees positions lo_b .. hi_b (hi_b is its own position; the last
// `window` positions when window > 0; a draft step sees what the main model has processed). Per token the block
// writes [sum of exp(score - m) * value (HD floats), m, sum of exp(score - m)] with m its largest score in the chunk.
#define ATT_T 64
__global__ void k_attn_a(const float* qr, const void* Kc, const void* Vc, float* part, int NH, int NKV, int HD, const int* ctl, int NCH, int window,
                         int B, int dk, int doff, int half, int wb) {
    __shared__ float red[512], q[4 * 512], sc[4][ATT_T];
    __shared__ int lo[4], hi[4];
    const int c = blockIdx.x / NH, h = blockIdx.x - c * NH, g = h / (NH / NKV), d = threadIdx.x, wp = d >> 5, lane = d & 31, NW = HD >> 5;
    const int pos0 = dk < 0 ? ctl[C_POS] : ctl[C_POS] - 1 + doff + dk, woff = wb ? ctl[C_WBASE] : 0;
    if (d < B) {
        const int pb = pos0 + d;
        lo[d] = (window > 0 && pb + 1 > window) ? pb + 1 - window : 0;
        hi[d] = dk < 0 ? pb : ctl[C_POS] - 1;
    }
    for (int b = 0; b < B; b++) q[b * 512 + d] = qr[((size_t)b * NH + h) * HD + d];
    __syncthreads();
    const int t0 = lo[0] + c * ATT_T, tend = min(t0 + ATT_T, hi[B - 1] + 1);       // this chunk's positions
    float* po = part + (size_t)(h * NCH + c) * B * (HD + 2);
    if (t0 >= tend) { if (d < B) { po[(size_t)d * (HD + 2) + HD] = -INFINITY; po[(size_t)d * (HD + 2) + HD + 1] = 0.f; } return; }
    for (int i = wp; t0 + i < tend; i += NW) {                                    // scores: one position per warp at a time
        const size_t kb = ((size_t)(t0 + i - woff) * NKV + g) * HD;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int j = lane; j < HD; j += 32) { const float kv = kv_get(Kc, kb + j, half); for (int b = 0; b < B; b++) a[b] += kv * q[b * 512 + j]; }
        for (int b = 0; b < B; b++) { const float v = wsum(a[b]); if (lane == 0) sc[b][i] = v; }
    }
    __syncthreads();
    for (int b = 0; b < B; b++) {                                                 // per token: largest visible score, then the weights
        float m = -INFINITY;
        if (d < ATT_T && t0 + d < tend && t0 + d >= lo[b] && t0 + d <= hi[b]) m = sc[b][d];
        red[d] = m; __syncthreads();
        for (int o = blockDim.x >> 1; o; o >>= 1) { if (d < o) red[d] = fmaxf(red[d], red[d + o]); __syncthreads(); }
        const float mx = red[0]; __syncthreads();
        if (d < ATT_T) sc[b][d] = (m > -INFINITY) ? expf(m - mx) : 0.f;
        __syncthreads();
        if (d == 0) { float sum = 0.f; for (int i = 0; i < ATT_T; i++) sum += sc[b][i]; po[(size_t)b * (HD + 2) + HD] = mx; po[(size_t)b * (HD + 2) + HD + 1] = sum; }
    }
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; t0 + i < tend; i++) { const float v = kv_get(Vc, ((size_t)(t0 + i - woff) * NKV + g) * HD + d, half); for (int b = 0; b < B; b++) o[b] += sc[b][i] * v; }
    for (int b = 0; b < B; b++) po[(size_t)b * (HD + 2) + d] = o[b];
}
// part 2: one block per (token, query head): put the chunks together, and the input sums for the output matrix
__global__ void k_attn_b(const float* part, float* out, float* o32, float* o16, int NH, int HD, int NCH, int B) {
    const int tk = blockIdx.x / NH, h = blockIdx.x - tk * NH, d = threadIdx.x;
    float mx = -INFINITY;
    for (int c = 0; c < NCH; c++) mx = fmaxf(mx, part[((size_t)(h * NCH + c) * B + tk) * (HD + 2) + HD]);
    float acc = 0.f, tot = 0.f;
    for (int c = 0; c < NCH; c++) {
        const float* po = part + ((size_t)(h * NCH + c) * B + tk) * (HD + 2);
        if (po[HD] == -INFINITY) continue;
        const float w = expf(po[HD] - mx);
        acc += w * po[d]; tot += w * po[HD + 1];
    }
    const size_t qo = ((size_t)tk * NH + h) * HD;
    out[qo + d] = acc / tot;
    if (o32) sums_of(out + qo, HD, o32 + qo / 32, o16 + qo / 16);
}
// ---- attention over a half precision global cache as multiplies (deep contexts)
// queries as columns of [NKV*HD]: the head's own key head filled in, the rest zero; tokens past B are zero columns
__global__ void k_gq(const float* qr, __half* QP, int NH, int NKV, int HD, int B) {
    const int c = blockIdx.x, b = c / NH, h = c - b * NH, g = h / (NH / NKV), d = threadIdx.x;
    for (int k = 0; k < NKV; k++) QP[((size_t)c * NKV + k) * HD + d] = __float2half((b < B && k == g) ? qr[((size_t)b * NH + h) * HD + d] : 0.f);
}
// one column of scores per (token, head) over n positions -> softmax over the visible ones as half, times `scale`
__global__ void k_gsoft(const float* S, __half* P, int n, const int* ctl, int NH, int B, int dk, float scale) {
    __shared__ float red[1024];
    const float* c = S + (size_t)blockIdx.x * n; __half* p = P + (size_t)blockIdx.x * n;
    const int b = blockIdx.x / NH, d = threadIdx.x;
    const int hi = b < B ? min(n - 1, dk < 0 ? ctl[C_POS] + b : ctl[C_POS] - 1) : -1;
    float m = -INFINITY;
    for (int r = d; r <= hi; r += blockDim.x) m = fmaxf(m, c[r]);
    red[d] = m; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (d < o) red[d] = fmaxf(red[d], red[d + o]); __syncthreads(); }
    const float mx = red[0]; __syncthreads();
    float sum = 0.f;
    for (int r = d; r <= hi; r += blockDim.x) sum += expf(c[r] - mx);
    const float tot = bsum(red, sum), inv = tot > 0.f ? scale / tot : 0.f;
    for (int r = d; r < n; r += blockDim.x) p[r] = __float2half(r <= hi ? expf(c[r] - mx) * inv : 0.f);
}
// the weighted values of each (token, head): its key head's part of the column, and the input sums for the output matrix
__global__ void k_gout(const float* O, float* out, float* o32, float* o16, int NH, int NKV, int HD, float back) {
    const int c = blockIdx.x, h = c % NH, g = h / (NH / NKV), d = threadIdx.x; const size_t qo = (size_t)c * HD;
    out[qo + d] = O[((size_t)c * NKV + g) * HD + d] * back;
    if (o32) sums_of(out + qo, HD, o32 + qo / 32, o16 + qo / 16);
}
// top TOPK of each logits row in three stages (chunks of 2048 sorted in shared memory, their best TOPK kept).
// blockIdx.y is the row; ini is null in the first stage (the index is the position).
__global__ void k_topk_stage(const float* __restrict__ inv, const int* __restrict__ ini, int n, int chunk, float* outv, int* outi, int in_stride, int out_stride) {
    __shared__ float sv[2048];
    __shared__ int si[2048];
    inv += (size_t)blockIdx.y * in_stride; if (ini) ini += (size_t)blockIdx.y * in_stride;
    outv += (size_t)blockIdx.y * out_stride; outi += (size_t)blockIdx.y * out_stride;
    const int base = blockIdx.x * chunk;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        const int g = base + i;
        const bool ok = i < chunk && g < n;
        float v = ok ? inv[g] : -INFINITY;
        if (v != v) v = -INFINITY;
        sv[i] = v;
        si[i] = ok ? (ini ? ini[g] : g) : 0x7fffffff;
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const float a = sv[i], b = sv[ixj];
                    const int ia = si[i], ib = si[ixj];
                    const bool a_first = (a > b) || (a == b && ia < ib);
                    const bool desc = (i & k) == 0;
                    if (desc ? !a_first : a_first) { sv[i] = b; sv[ixj] = a; si[i] = ib; si[ixj] = ia; }
                }
            }
            __syncthreads();
        }
    if (threadIdx.x < TOPK) { outv[blockIdx.x * TOPK + threadIdx.x] = sv[threadIdx.x]; outi[blockIdx.x * TOPK + threadIdx.x] = si[threadIdx.x]; }
}
// largest logit of each row: one block per row
__global__ void k_argmax(const float* lg, int V, int* dst) {
    __shared__ float bv[1024]; __shared__ int bi[1024];
    lg += (size_t)blockIdx.x * V;
    float m = -INFINITY; int at = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) if (lg[i] > m) { m = lg[i]; at = i; }
    bv[threadIdx.x] = m; bi[threadIdx.x] = at; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) {
        if (threadIdx.x < o) {
            const float a = bv[threadIdx.x + o]; const int ai = bi[threadIdx.x + o];
            if (a > bv[threadIdx.x] || (a == bv[threadIdx.x] && ai < bi[threadIdx.x])) { bv[threadIdx.x] = a; bi[threadIdx.x] = ai; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) dst[blockIdx.x] = bi[0];
}
// keep the drafts the model agrees with. Slots 1..ND hold drafts; out[j] is the model's pick after slot j. Every kept
// draft makes the next pick valid. Emits the picks, moves the position, puts the last pick in slot 0.
__global__ void k_accept(int* ctl, int* outtok, int ND, int cap) {
    int n = 0;
    while (n < ND && ctl[C_OUT + n] == ctl[C_TOK + 1 + n]) n++;
    const int cnt = ctl[C_CNT];
    for (int j = 0; j <= n; j++) if (cnt + j < cap) outtok[cnt + j] = ctl[C_OUT + j];
    ctl[C_CNT] = cnt + n + 1; ctl[C_TOK] = ctl[C_OUT + n]; ctl[C_POS] += n + 1; ctl[C_HIDX] = n; ctl[C_CYC] += 1; ctl[C_ACC] += n;
}

// ---------------------------------------------------------------- prompt processing: chunks of tokens through GEMMs
// Activations that feed a multiply are half precision [token][size]; sums are kept in single precision by cuBLAS.
__device__ __forceinline__ float w_at(const uint8_t* rp, int type, int i) {      // element i of a stored weight row
    const int l = i & 31;
    if (type == T_Q4K) {
        const int r = i & 255, sub = r >> 5; const uint8_t* bp = rp + (size_t)(i >> 8) * B4; const uint32_t q = bp[(sub >> 1) * 32 + l];
        return *(const float*)(bp + 144) * bp[128 + sub] * (float)((sub & 1) ? (q >> 4) : (q & 15)) - *(const float*)(bp + 148) * bp[136 + sub];
    }
    if (type == T_Q6K) return q6k_at(rp, i);
    if (type == T_Q80) { const uint8_t* bp = rp + (size_t)(i >> 5) * B8; return __half2float(*(const __half*)bp) * (float)(int8_t)bp[2 + l]; }
    if (type == T_Q50) {
        const uint8_t* bp = rp + (size_t)(i >> 5) * B5;
        const uint32_t qh = bp[2] | (bp[3] << 8) | (bp[4] << 16) | ((uint32_t)bp[5] << 24), qs = bp[6 + (l & 15)];
        return __half2float(*(const __half*)bp) * (float)((int)((l < 16 ? (qs & 15) : (qs >> 4)) | (((qh >> l) & 1) << 4)) - 16);
    }
    if (type == T_Q40) { const uint8_t* bp = rp + (size_t)(i >> 5) * B0; const uint32_t qs = bp[2 + (l & 15)]; return __half2float(*(const __half*)bp) * (float)((int)(l < 16 ? (qs & 15) : (qs >> 4)) - 8); }
    return ((const float*)rp)[i];
}
// a whole matrix to half precision, one warp per 32 consecutive values of a row; with `used`, only the slabs (experts)
// whose flag is set. CB = columns / 32, units = rows * CB, slab = units per expert.
__global__ void k_deq16(const uint8_t* W, int type, uint32_t rb, uint32_t CB, __half* out, uint32_t units, const int* used, uint32_t slab) {
    const uint32_t u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    if (u >= units) return;
    const int dst = used ? used[u / slab] : 0;                          // with `used`: the slab's place in the output, -1 to skip it
    if (dst < 0) return;
    const uint32_t row = u / CB, cb = u - row * CB;
    const size_t ou = used ? (size_t)dst * slab + (u % slab) : u;
    out[ou * 32 + lane] = __float2half(w_at(W + (size_t)row * rb, type, (int)(cb * 32 + lane)));
}
__global__ void k_sums_rows(const float* h, int n, float* s32, float* s16) {      // one block per token: sums for the K quant kernels
    sums_of(h + (size_t)blockIdx.x * n, n, s32 + blockIdx.x * (n / 32), s16 + blockIdx.x * (n / 16));
}
__global__ void k_h2f(const __half* a, float* b, size_t n) { const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = __half2float(a[i]); }
__global__ void k_pf_embed(const uint8_t* W, const int* tok, int E, float scale, float* x, int N) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * E) return;
    const int t = (int)(i / E);
    x[i] = scale * q6k_at(W + (size_t)tok[t] * (E / 256) * B6, (int)(i - (size_t)t * E));
}
__global__ void k_pf_hnorm(const float* x, const float* w, __half* h, int n, float eps) {                 // one block per token
    __shared__ float red[1024];
    x += (size_t)blockIdx.x * n; h += (size_t)blockIdx.x * n;
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    const float inv = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = __float2half(x[i] * inv * w[i]);
}
__global__ void k_pf_vec1(const __half* y, const float* x, const float* pan, const float* fnw, const float* gsc, const float* p2w,
                          float* ao, __half* h1, float* rin, __half* h2, int n, float eps, float rs) {
    __shared__ float red[1024];
    const size_t o = (size_t)blockIdx.x * n;
    y += o; x += o; ao += o; h1 += o; rin += o; h2 += o;
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __half2float(y[i]); s += v * v; }
    const float inv = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __half2float(y[i]) * inv * pan[i] + x[i]; ao[i] = v; s += v * v; }
    const float inv2 = rsqrtf(bsum(red, s) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = ao[i] * inv2; h1[i] = __float2half(v * fnw[i]); rin[i] = v * gsc[i] * rs; h2[i] = __float2half(v * p2w[i]); }
}
__global__ void k_pf_vec2(const __half* y1, float* y2, const float* w1, const float* w2, const float* w3, const float* ao, const float* sc, float* x, int n, float eps) {
    __shared__ float red[1024];
    const size_t o = (size_t)blockIdx.x * n;
    y1 += o; y2 += o; ao += o; x += o;
    float s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __half2float(y1[i]); s += v * v; }
    const float i1 = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) s += y2[i] * y2[i];
    const float i2 = rsqrtf(bsum(red, s) / n + eps);
    s = 0; for (int i = threadIdx.x; i < n; i += blockDim.x) { const float m = __half2float(y1[i]) * i1 * w1[i] + y2[i] * i2 * w2[i]; y2[i] = m; s += m * m; }
    const float i3 = rsqrtf(bsum(red, s) / n + eps), mul = sc ? sc[0] : 1.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = (y2[i] * i3 * w3[i] + ao[i]) * mul;
}
__global__ void k_pf_geglu(const __half* g, const __half* u, __half* h, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) h[i] = __float2half(gelu(__half2float(g[i])) * __half2float(u[i]));
}
__global__ void k_pf_geglu_exp(const __half* gu, __half* hh, int FE, size_t ncol) {       // gu is [column][gate FE | up FE]
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= ncol * FE) return;
    const size_t c = i / FE; const int j = (int)(i - c * FE);
    hh[i] = __float2half(gelu(__half2float(gu[c * 2 * FE + j])) * __half2float(gu[c * 2 * FE + FE + j]));
}
__global__ void k_pf_gather(const __half* h, const int* tokcol, __half* xg, int E, size_t ncol) {          // column c = input of token tokcol[c]
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= ncol * E) return;
    const size_t c = i / E; const int t = tokcol[c];                   // -1: a padding column
    xg[i] = t < 0 ? __float2half(0.f) : h[(size_t)t * E + (i - c * E)];
}
__global__ void k_pf_scatter(const __half* ye, const int* colof, const float* wts, float* y2, int N, int NU, int E) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)N * E) return;
    const int t = (int)(i / E), d = (int)(i - (size_t)t * E);
    float v = 0.f;
    for (int e = 0; e < NU; e++) v += wts[t * NU + e] * __half2float(ye[(size_t)colof[t * NU + e] * E + d]);
    y2[i] = v;
}
// attention for a chunk: one block per (4 tokens, query head) walks the cache 64 positions at a time and keeps a running
// softmax per token (largest score so far, sum of weights, weighted values). Token i sits at ctl[C_POS] + i.
__global__ void k_pf_attn(const float* qr, const void* Kc, const void* Vc, __half* out, int NH, int NKV, int HD, const int* ctl, int window, int N, int half, int wb) {
    __shared__ float red[512], q[4 * 512], sc[4][ATT_T], Mx[4], Sm[4], scl[4];
    __shared__ int lo[4], hi[4];
    const int gi = blockIdx.x / NH, h = blockIdx.x - gi * NH, g = h / (NH / NKV), d = threadIdx.x, wp = d >> 5, lane = d & 31, NW = HD >> 5;
    const int tb = 4 * gi, nb = min(4, N - tb), pos0 = ctl[C_POS] + tb, woff = wb ? ctl[C_WBASE] : 0;
    if (d < 4) {
        const int pb = pos0 + min(d, nb - 1);
        lo[d] = (window > 0 && pb + 1 > window) ? pb + 1 - window : 0; hi[d] = pb; Mx[d] = -INFINITY; Sm[d] = 0.f; scl[d] = 1.f;
    }
    for (int b = 0; b < nb; b++) q[b * 512 + d] = qr[((size_t)(tb + b) * NH + h) * HD + d];
    __syncthreads();
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t0 = lo[0]; t0 <= hi[nb - 1]; t0 += ATT_T) {
        const int tend = min(t0 + ATT_T, hi[nb - 1] + 1);
        for (int i = wp; t0 + i < tend; i += NW) {
            const size_t kb = ((size_t)(t0 + i - woff) * NKV + g) * HD;
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            for (int j = lane; j < HD; j += 32) { const float kv = kv_get(Kc, kb + j, half); for (int b = 0; b < nb; b++) a[b] += kv * q[b * 512 + j]; }
            for (int b = 0; b < nb; b++) { const float v = wsum(a[b]); if (lane == 0) sc[b][i] = v; }
        }
        __syncthreads();
        for (int b = 0; b < nb; b++) {
            float m = -INFINITY;
            if (d < ATT_T && t0 + d < tend && t0 + d >= lo[b] && t0 + d <= hi[b]) m = sc[b][d];
            red[d] = m; __syncthreads();
            for (int s = blockDim.x >> 1; s; s >>= 1) { if (d < s) red[d] = fmaxf(red[d], red[d + s]); __syncthreads(); }
            const float mc = red[0]; __syncthreads();
            if (d == 0) {
                if (mc > -INFINITY) { const float nm = fmaxf(Mx[b], mc); scl[b] = Mx[b] == -INFINITY ? 0.f : expf(Mx[b] - nm); Mx[b] = nm; }
                else scl[b] = 1.f;
            }
            __syncthreads();
            if (d < ATT_T) sc[b][d] = (m > -INFINITY) ? expf(m - Mx[b]) : 0.f;
            __syncthreads();
            if (d == 0) { float sum = 0.f; for (int i = 0; i < ATT_T; i++) sum += sc[b][i]; Sm[b] = Sm[b] * scl[b] + sum; }
        }
        __syncthreads();
        for (int b = 0; b < nb; b++) o[b] *= scl[b];
        for (int i = 0; t0 + i < tend; i++) { const float v = kv_get(Vc, ((size_t)(t0 + i - woff) * NKV + g) * HD + d, half); for (int b = 0; b < nb; b++) o[b] += sc[b][i] * v; }
        __syncthreads();
    }
    for (int b = 0; b < nb; b++) out[((size_t)(tb + b) * NH + h) * HD + d] = __float2half(o[b] / Sm[b]);
}

// attention for a chunk, the part between the two multiplies: S holds one column of scores per chunk token (n cached
// positions each); token t sits at position base + t and sees positions lo .. base + t (the last `window` when
// window > 0). Each column becomes its softmax over the visible positions, zero elsewhere. One block per token.
__global__ void k_pf_softmax(float* S, int n, const int* ctl, int window, int row0, int tok0) {      // row r is position row0 + r; column c is chunk token tok0 + c
    __shared__ float red[256];
    float* c = S + (size_t)blockIdx.x * n;
    const int pa = ctl[C_POS] + tok0 + blockIdx.x, pos = pa - row0, lo = max(0, ((window > 0 && pa + 1 > window) ? pa + 1 - window : 0) - row0), d = threadIdx.x;
    float m = -INFINITY;
    for (int r = lo + d; r <= pos; r += blockDim.x) m = fmaxf(m, c[r]);
    red[d] = m; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (d < o) red[d] = fmaxf(red[d], red[d + o]); __syncthreads(); }
    const float mx = red[0]; __syncthreads();
    float sum = 0.f;
    for (int r = lo + d; r <= pos; r += blockDim.x) { const float e = expf(c[r] - mx); c[r] = e; sum += e; }
    const float inv = 1.f / bsum(red, sum);
    for (int r = d; r < n; r += blockDim.x) c[r] = (r >= lo && r <= pos) ? c[r] * inv : 0.f;
}
// the same, for the half precision multiplies: S is left alone, the weights go to P as half, times `scale`
__global__ void k_pf_softmax_h(const float* S, __half* P, int n, const int* ctl, int window, int row0, int tok0, float scale, int per) {
    __shared__ float red[256];
    const float* c = S + (size_t)blockIdx.x * n; __half* p = P + (size_t)blockIdx.x * n;
    const int pa = ctl[C_POS] + tok0 + (int)(blockIdx.x % per), pos = pa - row0, lo = max(0, ((window > 0 && pa + 1 > window) ? pa + 1 - window : 0) - row0), d = threadIdx.x;
    float m = -INFINITY;
    for (int r = lo + d; r <= pos; r += blockDim.x) m = fmaxf(m, c[r]);
    red[d] = m; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (d < o) red[d] = fmaxf(red[d], red[d + o]); __syncthreads(); }
    const float mx = red[0]; __syncthreads();
    float sum = 0.f;
    for (int r = lo + d; r <= pos; r += blockDim.x) sum += expf(c[r] - mx);
    const float inv = scale / bsum(red, sum);
    for (int r = d; r < n; r += blockDim.x) p[r] = __float2half((r >= lo && r <= pos) ? expf(c[r] - mx) * inv : 0.f);
}
// queries of chunk tokens s0 .. s0+ns-1 as [head][token][HD] half, and the attention output back from that layout
__global__ void k_qhead(const float* qr, __half* q, int NH, int HD, int s0, int ns) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)NH * ns * HD) return;
    const size_t c = i / HD; const int d = (int)(i - c * HD), h = (int)(c / ns), tk = (int)(c - (size_t)h * ns);
    q[i] = __float2half(qr[((size_t)(s0 + tk) * NH + h) * HD + d]);
}
__global__ void k_ohead(const float* o, __half* att, int NH, int HD, int s0, int ns) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)NH * ns * HD) return;
    const size_t c = i / HD; const int d = (int)(i - c * HD), h = (int)(c / ns), tk = (int)(c - (size_t)h * ns);
    att[((size_t)(s0 + tk) * NH + h) * HD + d] = __float2half(o[i]);
}
__global__ void k_f2h(const float* a, __half* b, size_t n) { const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = __float2half(a[i]); }

// ---------------------------------------------------------------- host side
typedef std::chrono::high_resolution_clock hrc;
static Seg seg(const Ten& W, int mode, const float* x, const float* s32, const float* s16, float* y) {
    Seg s; memset(&s, 0, sizeof s);
    const bool kq = W.type == T_Q4K || W.type == T_Q6K, q32 = W.type == T_Q80 || W.type == T_Q50 || W.type == T_Q40 || W.type == T_F32;
    if (!kq && !q32) { printf("%s: matrix type %d is not supported yet\n", W.kind.c_str(), W.type); exit(1); }
    if ((kq && W.cols % 256) || W.cols % 32) { printf("%s: %d columns do not fit its block size\n", W.kind.c_str(), W.cols); exit(1); }
    if (kq && !s32) { printf("%s: a K quant matrix here needs input sums that this build does not compute\n", W.kind.c_str()); exit(1); }
    s.W = W.d; s.x = x; s.s32 = s32; s.s16 = s16; s.y = y; s.R = s.rows = s.ys = W.rows; s.type = W.type; s.mode = mode;
    s.xs = W.cols; s.ss32 = W.cols / 32; s.ss16 = W.cols / 16;
    s.NB = kq ? W.cols / 256 : W.cols / 32;
    s.rb = (size_t)s.NB * (W.type == T_Q4K ? B4 : W.type == T_Q6K ? B6 : W.type == T_Q80 ? B8 : W.type == T_Q50 ? B5 : W.type == T_Q40 ? B0 : 128);
    return s;
}
static void launch(int B, std::initializer_list<Seg> L) {
    Job J; memset(&J, 0, sizeof J);
    for (Seg s : L) { s.R0 = J.total; J.total += s.R; J.s[J.n++] = s; }
    CK(cudaGetLastError());
    const int grid = (J.total + 7) / 8;
    if (B == 1) k_multi<1><<<grid, 256, 0, g_st>>>(J);
    else if (B == 2) k_multi<2><<<grid, 256, 0, g_st>>>(J);
    else if (B == 3) k_multi<3><<<grid, 256, 0, g_st>>>(J);
    else k_multi<4><<<grid, 256, 0, g_st>>>(J);
}
static const Ten& tn(const std::string& n) {
    auto it = TT.find(n);
    if (it == TT.end() || !it->second.d) { printf("tensor %s missing\n", n.c_str()); exit(1); }
    return it->second;
}
static bool has(const std::string& n) { auto it = TT.find(n); return it != TT.end() && it->second.d; }
static double kvl(const std::string& k, int il) {                     // a per block value, or the single value for all blocks
    auto it = KV.find(k + "." + std::to_string(il));
    return it != KV.end() ? it->second : KV[k];
}
static size_t g_vram = 0;
// reads a manifest; names and keys get the prefix; returns the tensor names in file order and the model path
static std::string read_manifest(const char* path, const std::string& pre, std::vector<std::string>& order) {
    FILE* mf = fopen(path, "r"); if (!mf) { printf("cannot open %s\n", path); exit(1); }
    char line[2048], model[1024] = "", name[512];
    while (fgets(line, sizeof line, mf)) {
        if (line[0] == 'M') { strcpy(model, line + 2); model[strcspn(model, "\r\n")] = 0; }
        else if (line[0] == 'K') { double v; if (sscanf(line + 2, "%511s %lf", name, &v) == 2) KV[pre + name] = v; }
        else if (line[0] == 'T') {
            Ten t; unsigned long long off, nb;
            if (sscanf(line + 2, "%511s %d %d %d %d %llu %llu", name, &t.type, &t.rows, &t.cols, &t.ne, &off, &nb) != 7) continue;
            t.off = off; t.nbytes = nb; t.kind = pre + name;
            TT[pre + name] = t; order.push_back(pre + name);
        }
    }
    fclose(mf);
    return model;
}
static void load_weights(const std::string& model, const std::vector<std::string>& order) {
    FILE* f = fopen(model.c_str(), "rb"); if (!f) { printf("cannot open %s\n", model.c_str()); exit(1); }
    std::vector<uint8_t> buf, rep;
    for (auto& nm : order) {
        Ten& t = TT[nm];
        buf.resize(t.nbytes);
        _fseeki64(f, (long long)t.off, SEEK_SET);
        if (fread(buf.data(), 1, t.nbytes, f) != t.nbytes) { printf("short read of %s\n", nm.c_str()); exit(1); }
        const uint8_t* src = buf.data(); size_t n = t.nbytes;
        if (t.type == T_Q4K) {
            const size_t nb = t.nbytes / 144; rep.resize(nb * B4);
            for (size_t i = 0; i < nb; i++) {
                const uint8_t* s = buf.data() + i * 144; uint8_t* d = rep.data() + i * B4;
                memcpy(d, s + 16, 128);
                for (int j = 0; j < 8; j++) scale_min(j, s + 4, d + 128 + j, d + 136 + j);
                const float dd = h2f(s[0] | (s[1] << 8)), dm = h2f(s[2] | (s[3] << 8));
                memcpy(d + 144, &dd, 4); memcpy(d + 148, &dm, 4);
            }
            src = rep.data(); n = rep.size();
        } else if (t.type != T_Q6K && t.type != T_F32 && t.type != T_Q80 && t.type != T_Q50 && t.type != T_Q40) { printf("%s has type %d, not supported yet\n", nm.c_str(), t.type); exit(1); }
        CK(cudaMalloc(&t.d, n + 64)); CK(cudaMemcpy(t.d, src, n, cudaMemcpyHostToDevice)); g_vram += n;
    }
    fclose(f);
}

static int engine_main(int argc, char** argv, Server* srv) {
    if (argc < 2) { printf("usage: g4_engine MANIFEST --ids a,b,c [--gen N] [--dump FILE] [--bench N] [--draft MANIFEST] [--nd 0,1,2,3] [--doff 0|1] [--ddump FILE] [--device D]\n"); return 1; }
    std::vector<int> ids, nds, eos; int ctx_arg = srv ? 0 : 4096, KVH = srv ? 1 : 0, wcap_arg = 4096; int gen = 0, device = 0, bench = 0, DOFF = 1, PF = 1; bool parts = false, pfprof = false; const char *dump = nullptr, *dman = nullptr, *ddump = nullptr, *outf = nullptr;
    auto ints = [](char* s, std::vector<int>& v) { for (char* p = strtok(s, ","); p; p = strtok(nullptr, ",")) v.push_back(atoi(p)); };
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--ids" && i + 1 < argc) ints(argv[++i], ids);
        else if (a == "--idsfile" && i + 1 < argc) {
            FILE* fi = fopen(argv[++i], "rb"); if (!fi) { printf("cannot open %s\n", argv[i]); return 1; }
            static char big[1 << 20]; const size_t nr = fread(big, 1, sizeof big - 1, fi); big[nr] = 0; fclose(fi);
            ints(big, ids);
        }
        else if (a == "--nd" && i + 1 < argc) ints(argv[++i], nds);
        else if (a == "--eos" && i + 1 < argc) ints(argv[++i], eos);
        else if (a == "--gen" && i + 1 < argc) gen = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--draft" && i + 1 < argc) dman = argv[++i];
        else if (a == "--ddump" && i + 1 < argc) ddump = argv[++i];
        else if (a == "--out" && i + 1 < argc) outf = argv[++i];
        else if (a == "--doff" && i + 1 < argc) DOFF = atoi(argv[++i]);
        else if (a == "--bench" && i + 1 < argc) bench = atoi(argv[++i]);
        else if (a == "--device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--parts") parts = true;
        else if (a == "--ctx" && i + 1 < argc) ctx_arg = atoi(argv[++i]);
        else if (a == "--kvhalf" && i + 1 < argc) KVH = atoi(argv[++i]) ? 1 : 0;
        else if (a == "--wcap" && i + 1 < argc) wcap_arg = atoi(argv[++i]);
        else if (a == "--pfprof") pfprof = true;
        else if (a == "--pf" && i + 1 < argc) PF = atoi(argv[++i]);
    }
    if (ids.empty() && !srv) { printf("no prompt ids\n"); return 1; }
    if (nds.empty()) nds.push_back(0);
    if (device < 0) {                                                 // newest card, then the one with most memory (no context is made on the others)
        int nd_ = 0, best = 0; long long bk = -1; cudaGetDeviceCount(&nd_);
        for (int i = 0; i < nd_; i++) { cudaDeviceProp pr; if (cudaGetDeviceProperties(&pr, i) != cudaSuccess) continue;
            const long long k = ((long long)pr.major * 100 + pr.minor) * 1000000 + (long long)(pr.totalGlobalMem >> 20); if (k > bk) { bk = k; best = i; } }
        device = best;
    }
    CK(cudaSetDevice(device));
    auto t0 = hrc::now();
    std::vector<std::string> order, dorder;
    const std::string model = read_manifest(argv[1], "", order);
    load_weights(model, order);
    if (dman) { const std::string dm = read_manifest(dman, "d.", dorder); load_weights(dm, dorder); }
    const int NL = (int)KV["block_count"], E = (int)KV["embedding_length"], FF = (int)KV["feed_forward_length"];
    const int NH = (int)KV["attention.head_count"], HDG = (int)KV["attention.key_length"], HDS = (int)KV["attention.key_length_swa"];
    const int WIN = (int)KV["attention.sliding_window"], NE = (int)KV["expert_count"], NU = (int)KV["expert_used_count"];
    const int FE = (int)KV["expert_feed_forward_length"], WCAP = wcap_arg, CAPTOK = 16384;
    int CTX = 0;                                                      // positions the global blocks can hold; set by alloc_ctx
    const float BASEG = (float)KV["rope.freq_base"], BASES = (float)KV["rope.freq_base_swa"], EPS = (float)KV["attention.layer_norm_rms_epsilon"];
    const float CAP = (float)KV["final_logit_softcapping"];
    std::vector<int> SWA(NL), NKVL(NL), HDL(NL);
    for (int il = 0; il < NL; il++) { SWA[il] = kvl("attention.sliding_window_pattern", il) != 0; NKVL[il] = (int)kvl("attention.head_count_kv", il); HDL[il] = SWA[il] ? HDS : HDG; }
    if (NE > 256 || NU > 32 || HDG > 512 || HDS > 512 || E % 256) { printf("model shape outside what this build handles\n"); return 1; }
    const int DNL = dman ? (int)KV["d.block_count"] : 0, DE = dman ? (int)KV["d.embedding_length"] : 32, DFF = dman ? (int)KV["d.feed_forward_length"] : 32;
    const int DNH = dman ? (int)KV["d.attention.head_count"] : NH;
    if (dman && (NL < 2 || !SWA[NL - 2] || SWA[NL - 1] || DNH != NH || DE > 1024 * 4)) { printf("draft head does not fit this model the way this build expects\n"); return 1; }
    // ---- state and scratch: everything per token is [MAXB][size]
    auto dev = [&](size_t nfloat) { float* p; CK(cudaMalloc(&p, nfloat * 4)); CK(cudaMemset(p, 0, nfloat * 4)); g_vram += nfloat * 4; return p; };
    const int AD = NH * std::max(HDG, HDS);
    const size_t M = MAXB;
    float *x = dev(M * E), *h = dev(M * E), *y = dev(M * E), *y1 = dev(M * E), *y2 = dev(M * E), *ao = dev(M * E), *h1 = dev(M * E), *h2 = dev(M * E), *rin = dev(M * E);
    float *s32 = dev(M * E / 32 + 64), *s16 = dev(M * E / 16 + 64), *a32 = dev(M * E / 32 + 64), *a16 = dev(M * E / 16 + 64), *b32 = dev(M * E / 32 + 64), *b16 = dev(M * E / 16 + 64);
    float *qf = dev(M * AD), *kk = dev(M * AD), *vv = dev(M * AD), *att = dev(M * AD), *o32 = dev(M * AD / 32 + 64), *o16 = dev(M * AD / 16 + 64), *qr = dev(M * AD), *part = nullptr, *GS1 = nullptr, *GS2 = nullptr;
    int g_cap = 256;                                                 // positions the attention launches cover; graphs are captured for a cap
    float *fh = dev(M * FF), *hh = dev(M * NU * FE), *wts = dev(M * NU + 64), *lgr = dev(M * NE + 64);
    const Ten& emb = tn("token_embd.weight");
    const Ten& outw = has("output.weight") ? tn("output.weight") : emb;
    const int V = outw.rows;
    float* logits = dev(M * V);
    float *tv1 = dev(M * 8192), *tv2 = dev(M * 256), *tv3 = dev(M * TOPK); int *ti1, *ti2, *ti3; CK(cudaMalloc(&ti1, M * 8192 * 4)); CK(cudaMalloc(&ti2, M * 256 * 4)); CK(cudaMalloc(&ti3, M * TOPK * 4));
    float *dxh = dev(2 * E), *dcur = dev(DE), *dhn = dev(DE), *dh = dev(E), *dqf = dev(AD), *datt = dev(AD), *dy = dev(DE), *dao = dev(DE), *dh1 = dev(DE), *dfh = dev(DFF), *dy1 = dev(DE), *dlog = dev(V);
    int *ctl, *outtok, *sel; CK(cudaMalloc(&ctl, 64 * 4)); CK(cudaMemset(ctl, 0, 64 * 4)); CK(cudaMalloc(&outtok, CAPTOK * 4)); CK(cudaMalloc(&sel, (M * NU + 64) * 4));
    std::vector<float*> Kc(NL), Vc(NL);
    if (WIN + 2 * 1024 + 8 * MAXB > WCAP) { printf("sliding window of %d does not fit the window cache\n", WIN); return 1; }
    for (int il = 0; il < NL; il++) if (SWA[il]) { Kc[il] = dev((size_t)WCAP * NKVL[il] * HDL[il]); Vc[il] = dev((size_t)WCAP * NKVL[il] * HDL[il]); }
    auto KH = [&](int il) { return (!SWA[il] && KVH) ? 1 : 0; };
    int wbase = 0;                                                    // first position the window caches hold
    // Global caches, sized last: `want` positions, or with want <= 0 as many as fit in what is free on the card
    auto alloc_ctx = [&](int want) {
        size_t per = (size_t)NH * M * (std::max(HDG, HDS) + 2) * 4 / ATT_T + 16;
        for (int il = 0; il < NL; il++) if (!SWA[il]) per += (size_t)2 * NKVL[il] * HDL[il] * (KVH ? 2 : 4);
        const int lim = std::min(131072, KV.count("context_length") && KV["context_length"] >= 4096 ? (int)KV["context_length"] : 131072);
        size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot));
        const long long room = (long long)fr - (768ll << 20);          // left free for the driver and other programs
        const int fit = room > 0 ? (int)std::min<long long>(room / (long long)per, 1 << 20) / 1024 * 1024 : 0;
        if (want <= 0) want = fit;
        else if (want > fit) printf("context of %d does not fit (%.1f GiB free); using %d\n", want, fr / 1073741824.0, fit);
        CTX = std::max(2048, std::min(std::min(want, fit), lim) / 1024 * 1024);
        if (fit < 2048) { g_err = "not enough free GPU memory for the attention cache"; printf("%s\n", g_err.c_str()); return false; }
        for (int il = 0; il < NL; il++) if (!SWA[il]) {
            const size_t nb = (size_t)CTX * NKVL[il] * HDL[il] * (KVH ? 2 : 4);
            void *a, *b; CK(cudaMalloc(&a, nb)); CK(cudaMalloc(&b, nb)); CK(cudaMemset(a, 0, nb)); CK(cudaMemset(b, 0, nb)); g_vram += 2 * nb;
            Kc[il] = (float*)a; Vc[il] = (float*)b;
        }
        part = dev((size_t)NH * (CTX / ATT_T + 2) * M * (std::max(HDG, HDS) + 2));
        return true;
    };
    // window caches: make room for positions up to pos + count by moving the last WIN positions to the front
    auto wroom = [&](int pos, int count) {
        if (pos + count - wbase <= WCAP) return;
        const int nw = std::max(0, pos - WIN), keep = pos - nw;
        CK(cudaDeviceSynchronize());
        for (int il = 0; il < NL; il++) if (SWA[il]) {
            const size_t st = (size_t)NKVL[il] * HDL[il] * 4;
            CK(cudaMemcpy(Kc[il], (char*)Kc[il] + (size_t)(nw - wbase) * st, (size_t)keep * st, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(Vc[il], (char*)Vc[il] + (size_t)(nw - wbase) * st, (size_t)keep * st, cudaMemcpyDeviceToDevice));
        }
        wbase = nw; CK(cudaMemcpy(ctl + C_WBASE, &wbase, 4, cudaMemcpyHostToDevice));
    };
    printf("loaded in %.1f s: %d blocks, width %d, %d experts (%d used)%s, %.2f GiB on the GPU\n", std::chrono::duration<double>(hrc::now() - t0).count(), NL, E, NE, NU, dman ? ", draft head" : "", g_vram / 1073741824.0);
    if (emb.type != T_Q6K) { printf("token_embd type %d not supported yet\n", emb.type); return 1; }

    std::vector<float> hl(V), hx(E), dumpv;
    auto grab = [&](const float* p) { CK(cudaMemcpy(hx.data(), p, (size_t)E * 4, cudaMemcpyDeviceToHost)); dumpv.insert(dumpv.end(), hx.begin(), hx.end()); };
    // ---- one pass of the main model over B tokens (slots 0..B-1 of the control block)
    cublasHandle_t cb = nullptr;
    float *PS = nullptr, *GO = nullptr; __half *P16 = nullptr, *GQ16 = nullptr;
    const int GATT = getenv("SPW_G4_GATT") ? atoi(getenv("SPW_G4_GATT")) : 4096;
    auto ugem = [&](int il) { return cb && KH(il) && g_cap > GATT; };
    auto gattn = [&](int src, int B, int dk, float* outp, float* s32p, float* s16p) {
        const int HD = HDL[src], NKV = NKVL[src], ld = NKV * HD, cols = MAXB * NH, n = g_cap; const float one = 1.f, zero = 0.f;
        cublasSetStream(cb, g_st);
        k_gq<<<cols, HD, 0, g_st>>>(qr, GQ16, NH, NKV, HD, B);
        cublasStatus_t s1 = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, cols, ld, &one, (const __half*)Kc[src], CUDA_R_16F, ld, GQ16, CUDA_R_16F, ld, &zero, PS, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_gsoft<<<cols, 1024, 0, g_st>>>(PS, P16, n, ctl, NH, B, dk, 1024.f);
        cublasStatus_t s2 = cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, ld, cols, n, &one, (const __half*)Vc[src], CUDA_R_16F, ld, P16, CUDA_R_16F, n, &zero, GO, CUDA_R_32F, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS error %d %d in decode attention\n", (int)s1, (int)s2); exit(1); }
        k_gout<<<B * NH, HD, 0, g_st>>>(GO, outp, s32p, s16p, NH, NKV, HD, 1.f / 1024.f);
    };
    auto pass = [&](int B, bool want, bool dmp) {
        k_embed<<<(B * E + 255) / 256, 256, 0, g_st>>>(emb.d, ctl, E, sqrtf((float)E), x, B);
        k_hnorm<<<B, 1024, 0, g_st>>>(x, tn("blk.0.attn_norm.weight").f(), h, s32, s16, E, EPS);
        for (int il = 0; il < NL; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const int HD = HDL[il], NKV = NKVL[il];
            const bool hasv = has(p + "attn_v.weight");
            const Ten &Q = tn(p + "attn_q.weight"), &K = tn(p + "attn_k.weight"), &O = tn(p + "attn_output.weight");
            if (Q.rows != NH * HD || K.rows != NKV * HD || O.cols != NH * HD) { printf("attention tensor layout not supported yet\n"); exit(1); }
            if (hasv) launch(B, {seg(Q, 0, h, s32, s16, qf), seg(K, 0, h, s32, s16, kk), seg(tn(p + "attn_v.weight"), 0, h, s32, s16, vv)});
            else launch(B, {seg(Q, 0, h, s32, s16, qf), seg(K, 0, h, s32, s16, kk)});
            const float base = SWA[il] ? BASES : BASEG; const float* fac = SWA[il] ? nullptr : tn("rope_freqs.weight").f();
            const int NCH = ((SWA[il] ? std::min(g_cap, WIN + MAXB) : g_cap) + ATT_T - 1) / ATT_T;
            k_prep<<<B * (NKV + NH), HD, 0, g_st>>>(qf, kk, hasv ? vv : kk, tn(p + "attn_q_norm.weight").f(), tn(p + "attn_k_norm.weight").f(), qr, Kc[il], Vc[il], NH, NKV, NKV, HD, ctl, base, fac, EPS, B, -1, 0, KH(il), SWA[il]);
            if (ugem(il)) gattn(il, B, -1, att, o32, o16);
            else {
                k_attn_a<<<NH * NCH, HD, 0, g_st>>>(qr, Kc[il], Vc[il], part, NH, NKV, HD, ctl, NCH, SWA[il] ? WIN : 0, B, -1, 0, KH(il), SWA[il]);
                k_attn_b<<<B * NH, HD, 0, g_st>>>(part, att, o32, o16, NH, HD, NCH, B);
            }
            launch(B, {seg(O, 0, att, o32, o16, y)});
            const Ten &FG = tn(p + "ffn_gate.weight"), &FU = tn(p + "ffn_up.weight"), &FD = tn(p + "ffn_down.weight");
            const Ten &G = tn(p + "ffn_gate_inp.weight"), &GU = tn(p + "ffn_gate_up_exps.weight"), &DN = tn(p + "ffn_down_exps.weight");
            if (FG.type != FU.type || FG.rows != FU.rows || FG.rows != FF || FD.type == T_Q4K || FD.type == T_Q6K || GU.rows != 2 * FE || DN.cols != FE || DN.type == T_Q4K || DN.type == T_Q6K
                || DN.rows != E || G.rows != NE) { printf("feed forward tensor layout not supported yet\n"); exit(1); }
            k_vec1<<<B, 1024, 0, g_st>>>(y, x, tn(p + "post_attention_norm.weight").f(), tn(p + "ffn_norm.weight").f(), tn(p + "ffn_gate_inp.scale").f(), tn(p + "pre_ffw_norm_2.weight").f(),
                                        ao, h1, rin, h2, a32, a16, b32, b16, E, EPS, 1.f / sqrtf((float)E));
            if (dmp) grab(ao);
            Seg pr = seg(FG, 1, h1, a32, a16, fh); pr.W2 = FU.d;
            launch(B, {pr, seg(G, 0, rin, nullptr, nullptr, lgr)});
            k_select<<<B, NE, 0, g_st>>>(lgr, tn(p + "ffn_down_exps.scale").f(), sel, wts, NE, NU);
            Seg xp = seg(GU, 2, h2, b32, b16, hh); xp.R = B * NU * FE; xp.FE = FE; xp.NU = NU; xp.sel = sel;
            launch(B, {xp, seg(FD, 0, fh, nullptr, nullptr, y1)});
            Seg xd = seg(DN, 3, hh, nullptr, nullptr, y2); xd.R = B * DN.rows; xd.FE = FE; xd.NU = NU; xd.sel = sel; xd.wts = wts;
            launch(B, {xd});
            const bool lastb = il + 1 == NL;
            k_vec2<<<B, 1024, 0, g_st>>>(y1, y2, tn(p + "post_ffw_norm_1.weight").f(), tn(p + "post_ffw_norm_2.weight").f(), tn(p + "post_ffw_norm.weight").f(), ao,
                                        has(p + "layer_output_scale.weight") ? tn(p + "layer_output_scale.weight").f() : nullptr, x,
                                        tn(lastb ? "output_norm.weight" : "blk." + std::to_string(il + 1) + ".attn_norm.weight").f(), h, s32, s16, E, EPS);
            if (dmp) grab(x);
        }
        if (want) launch(B, {seg(outw, 0, h, s32, s16, logits)});
    };
    // ---- one step of the draft head: reads slot k and the running state, writes its pick into slot k + 1
    auto dstep = [&](int k) {
        k_dpre<<<(2 * E + 255) / 256, 256, 0, g_st>>>(emb.d, ctl, E, sqrtf((float)E), h, dh, dxh, k);
        launch(1, {seg(tn("d.nextn.pre_projection.weight"), 0, dxh, nullptr, nullptr, dcur)});
        k_hnorm<<<1, 1024, 0, g_st>>>(dcur, tn("d.blk.0.attn_norm.weight").f(), dhn, nullptr, nullptr, DE, EPS);
        for (int il = 0; il < DNL; il++) {
            const std::string p = "d.blk." + std::to_string(il) + ".";
            const bool swa = kvl("d.attention.sliding_window_pattern", il) != 0;
            const int src = swa ? NL - 2 : NL - 1, HD = HDL[src];
            const Ten &Q = tn(p + "attn_q.weight"), &O = tn(p + "attn_output.weight"), &FG = tn(p + "ffn_gate.weight"), &FU = tn(p + "ffn_up.weight"), &FD = tn(p + "ffn_down.weight");
            if (Q.rows != NH * HD || O.cols != NH * HD || Q.cols != DE || FG.rows != DFF || FD.cols != DFF) { printf("draft head tensor layout not supported yet\n"); exit(1); }
            launch(1, {seg(Q, 0, dhn, nullptr, nullptr, dqf)});
            const int NCH = ((swa ? std::min(g_cap, WIN + MAXB) : g_cap) + ATT_T - 1) / ATT_T;
            k_prep<<<NH, HD, 0, g_st>>>(dqf, nullptr, nullptr, tn(p + "attn_q_norm.weight").f(), nullptr, qr, nullptr, nullptr, NH, NKVL[src], 0, HD, ctl,
                                       swa ? BASES : BASEG, swa ? nullptr : tn("d.rope_freqs.weight").f(), EPS, 1, k, DOFF, 0, 0);
            if (ugem(src)) gattn(src, 1, k, datt, nullptr, nullptr);
            else {
                k_attn_a<<<NH * NCH, HD, 0, g_st>>>(qr, Kc[src], Vc[src], part, NH, NKVL[src], HD, ctl, NCH, swa ? WIN : 0, 1, k, DOFF, KH(src), SWA[src]);
                k_attn_b<<<NH, HD, 0, g_st>>>(part, datt, nullptr, nullptr, NH, HD, NCH, 1);
            }
            launch(1, {seg(O, 0, datt, nullptr, nullptr, dy)});
            k_dvec1<<<1, 1024, 0, g_st>>>(dy, dcur, tn(p + "post_attention_norm.weight").f(), tn(p + "ffn_norm.weight").f(), dao, dh1, DE, EPS);
            Seg pr = seg(FG, 1, dh1, nullptr, nullptr, dfh); pr.W2 = FU.d;
            launch(1, {pr});
            launch(1, {seg(FD, 0, dfh, nullptr, nullptr, dy1)});
            k_dvec2<<<1, 1024, 0, g_st>>>(dy1, tn(p + "post_ffw_norm.weight").f(), dao, tn(p + "layer_output_scale.weight").f(), dcur,
                                         tn(il + 1 == DNL ? "d.output_norm.weight" : "d.blk." + std::to_string(il + 1) + ".attn_norm.weight").f(), dhn, DE, EPS);
        }
        launch(1, {seg(tn("d.token_embd.weight"), 0, dhn, nullptr, nullptr, dlog), seg(tn("d.nextn.post_projection.weight"), 0, dhn, nullptr, nullptr, dh)});
        k_argmax<<<1, 1024, 0, g_st>>>(dlog, V, ctl + C_TOK + 1 + k);
    };
    auto top5 = [&](const std::vector<float>& lg, const char* label, int stepno) {
        const float mx = *std::max_element(lg.begin(), lg.end());
        double sum = 0; for (float v : lg) sum += exp((double)v - mx);
        std::vector<int> idx(V); for (int i = 0; i < V; i++) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        printf("%s %d:", label, stepno);
        for (int i = 0; i < 5; i++) printf("  %d %.3f", idx[i], exp((double)lg[idx[i]] - mx) / sum);
        printf("\n"); fflush(stdout);
    };
    auto fetch_logits = [&]() { CK(cudaMemcpy(hl.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost)); if (CAP > 0) for (float& v : hl) v = CAP * tanhf(v / CAP); };
    auto pick = [&](int nd) { k_argmax<<<nd + 1, 1024, 0, g_st>>>(logits, V, ctl + C_OUT); k_accept<<<1, 1, 0, g_st>>>(ctl, outtok, nd, CAPTOK); };
    // ---- prompt processing in chunks: every matrix is unpacked to half precision once per chunk and multiplied with cuBLAS
    const int PFN = 2048;                                             // tokens per chunk at most
    const size_t PSCAP = (size_t)(getenv("SPW_G4_PSMB") ? atoi(getenv("SPW_G4_PSMB")) : 32) << 20;                            // floats in the score buffer: positions times chunk tokens
    // largest chunk at this position: the scores of a global block (every position by every chunk token) must fit
    auto chunk_max = [&](int) { return PFN; };
    __half *W16 = nullptr, *H16, *Q16, *K16, *V16, *ATT16, *Y16, *H1_16, *H2_16, *G16, *U16, *FH16, *Y1_16, *XG16, *GUO16, *HH16, *YE16;
    __half *WK16 = nullptr, *WV16 = nullptr;
    float *PX, *PAO, *PY2, *PRIN, *PLG, *pqf, *pkk, *pvv, *pqr, *pwts, *ph2, *pb32, *pb16, *phh;
    const int PFS = 64;                                               // chunks up to this size send the experts through the decode kernels
    const size_t CMAX = std::max((size_t)PFN * NU, (size_t)NE * 256);   // expert columns: compact, or every expert padded to the same count
    int *ptok, *psel, *ptokcol, *pcolof, *pused = nullptr;
    auto devh = [&](size_t n) { __half* q; CK(cudaMalloc(&q, n * 2)); g_vram += n * 2; return q; };
    auto devi = [&](size_t n) { int* q; CK(cudaMalloc(&q, n * 4)); return q; };
    auto pf_init = [&]() {
        if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS did not start\n"); exit(1); }
        size_t big = 0;
        for (auto& kv : TT) if (kv.first.rfind("blk.", 0) == 0 && kv.second.type != T_F32) big = std::max(big, (size_t)kv.second.rows * kv.second.cols * kv.second.ne);
        const size_t n = PFN;
        W16 = devh(big); H16 = devh(n * E); Q16 = devh(n * AD); K16 = devh(n * AD); V16 = devh(n * AD); ATT16 = devh(n * AD); Y16 = devh(n * E);
        H1_16 = devh(n * E); H2_16 = devh(n * E); G16 = devh(n * FF); U16 = devh(n * FF); FH16 = devh(n * FF); Y1_16 = devh(n * E);
        XG16 = devh(CMAX * E); GUO16 = devh(CMAX * 2 * FE); HH16 = devh(CMAX * FE); YE16 = devh(CMAX * E);
        ph2 = dev((size_t)PFS * E); pb32 = dev((size_t)PFS * E / 32 + 64); pb16 = dev((size_t)PFS * E / 16 + 64); phh = dev((size_t)PFS * NU * FE);
        PX = dev(n * E); PAO = dev(n * E); PY2 = dev(n * E); PRIN = dev(n * E); PLG = dev(n * NE); pqf = dev(n * AD); pkk = dev(n * AD); pvv = dev(n * AD); pqr = dev(n * AD);
        PS = dev(PSCAP); P16 = devh(PSCAP);
        { size_t mg = 0; for (int il = 0; il < NL; il++) if (!SWA[il]) mg = std::max(mg, (size_t)NKVL[il] * HDL[il]); GQ16 = devh((size_t)MAXB * NH * mg + 64); GO = dev((size_t)MAXB * NH * mg + 64); }
        { size_t mw = 0; for (int il = 0; il < NL; il++) if (SWA[il]) mw = std::max(mw, (size_t)NKVL[il] * HDL[il]); WK16 = devh((size_t)WCAP * mw + 64); WV16 = devh((size_t)WCAP * mw + 64); }
        pwts = dev(n * NU); pused = devi(NE + 64); ptok = devi(n); psel = devi(n * NU); ptokcol = devi(CMAX); pcolof = devi(n * NU);
    };
    auto cbck = [&](cublasStatus_t st, int line) { if (st != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS error %d at line %d\n", (int)st, line); exit(1); } };
    // Y [n][R] = A [R][C] times B [n][C], all half precision, sums in single precision
    auto gemm16 = [&](const __half* A, int R, int C, const __half* B, int n, __half* Y) {
        const float one = 1.f, zero = 0.f;
        cbck(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, n, C, &one, A, CUDA_R_16F, C, B, CUDA_R_16F, C, &zero, Y, CUDA_R_16F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
    };
    auto deq = [&](const Ten& W, bool masked = false) {
        const bool kq = W.type == T_Q4K || W.type == T_Q6K; const int NB = kq ? W.cols / 256 : W.cols / 32;
        const size_t rb = (size_t)NB * (W.type == T_Q4K ? B4 : W.type == T_Q6K ? B6 : W.type == T_Q80 ? B8 : W.type == T_Q50 ? B5 : W.type == T_Q40 ? B0 : 128);
        const uint32_t CB = W.cols / 32, units = (uint32_t)((size_t)W.rows * W.ne * CB);
        k_deq16<<<(units + 7) / 8, 256>>>(W.d, W.type, (uint32_t)rb, CB, W16, units, masked ? pused : nullptr, (uint32_t)W.rows * CB);
    };
    auto gm = [&](const Ten& W, const __half* B, int n, __half* Y) { deq(W); gemm16(W16, W.rows, W.cols, B, n, Y); };
    std::vector<int> hsel, htokcol, hcolof, hoff;
    std::map<std::string, double> pft; auto pfc = hrc::now(); int st_pad = 0, st_loop = 0, st_used = 0, st_blk = 0; long long st_nmax = 0;
    auto mark = [&](const char* what) { if (!pfprof) return; cudaDeviceSynchronize(); const auto now = hrc::now(); pft[what] += std::chrono::duration<double, std::milli>(now - pfc).count(); pfc = now; };
    auto prefill = [&](const int* toks, int N, int base) {
        wroom(base, N);
        cublasSetStream(cb, 0);
        CK(cudaMemcpy(ptok, toks, (size_t)N * 4, cudaMemcpyHostToDevice));
        const int c5[5] = {0, 0, 0, 0, base}; CK(cudaMemcpy(ctl, c5, sizeof c5, cudaMemcpyHostToDevice));
        k_pf_embed<<<(unsigned)(((size_t)N * E + 255) / 256), 256>>>(emb.d, ptok, E, sqrtf((float)E), PX, N);
        if (pfprof) { cudaDeviceSynchronize(); pfc = hrc::now(); }
        for (int il = 0; il < NL; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const int HD = HDL[il], NKV = NKVL[il];
            const bool hasv = has(p + "attn_v.weight");
            const Ten &Q = tn(p + "attn_q.weight"), &K = tn(p + "attn_k.weight"), &O = tn(p + "attn_output.weight");
            k_pf_hnorm<<<N, 1024>>>(PX, tn(p + "attn_norm.weight").f(), H16, E, EPS);
            gm(Q, H16, N, Q16); k_h2f<<<(unsigned)(((size_t)N * Q.rows + 255) / 256), 256>>>(Q16, pqf, (size_t)N * Q.rows);
            gm(K, H16, N, K16); k_h2f<<<(unsigned)(((size_t)N * K.rows + 255) / 256), 256>>>(K16, pkk, (size_t)N * K.rows);
            if (hasv) { const Ten& Vw = tn(p + "attn_v.weight"); gm(Vw, H16, N, V16); k_h2f<<<(unsigned)(((size_t)N * Vw.rows + 255) / 256), 256>>>(V16, pvv, (size_t)N * Vw.rows); }
            mark("attention q, k, v: unpack and multiply");
            const float base_ = SWA[il] ? BASES : BASEG; const float* fac = SWA[il] ? nullptr : tn("rope_freqs.weight").f();
            k_prep<<<N * (NKV + NH), HD>>>(pqf, pkk, hasv ? pvv : pkk, tn(p + "attn_q_norm.weight").f(), tn(p + "attn_k_norm.weight").f(), pqr, Kc[il], Vc[il], NH, NKV, NKV, HD, ctl, base_, fac, EPS, N, -1, 0, KH(il), SWA[il]);
            if (N <= 256 && !(KH(il) != 0 && base + N > GATT)) k_pf_attn<<<((N + 3) / 4) * NH, HD>>>(pqr, Kc[il], Vc[il], ATT16, NH, NKV, HD, ctl, SWA[il] ? WIN : 0, N, KH(il), SWA[il]);
            else {   // per query head: scores over the cached positions, masked softmax, weighted values (into pqf, which is free again)
                const bool hp = SWA[il] || KH(il) != 0;                   // half precision multiplies on the tensor cores
                const int row0 = SWA[il] ? std::max(wbase, std::max(0, base - WIN + 1)) : 0, n = base + N - row0; const float one = 1.f, zero = 0.f;
                const int NS = (int)std::max<size_t>(1, std::min<size_t>(N, PSCAP / n));      // chunk tokens per score matrix
                const int ld = NKV * HD;
                if (hp) {
                    const __half *K16c = (const __half*)Kc[il], *V16c = (const __half*)Vc[il];
                    if (SWA[il]) {                                        // the rows this chunk can see, as half
                        const size_t off = (size_t)(row0 - wbase) * ld, cnt = (size_t)n * ld;
                        k_f2h<<<(unsigned)((cnt + 255) / 256), 256>>>(Kc[il] + off, WK16, cnt); k_f2h<<<(unsigned)((cnt + 255) / 256), 256>>>(Vc[il] + off, WV16, cnt);
                        K16c = WK16; V16c = WV16;
                    }
                    const float back = 1.f / 1024.f;
                    if (SWA[il]) for (int s0 = 0; s0 < N; s0 += 512) {     // slices of tokens over the rows they can see, all key heads in one call
                        const int ns = std::min(512, N - s0), HPK = NH / NKV, r0s = std::max(row0, base + s0 - WIN + 1), nr = base + s0 + ns - r0s;
                        const size_t off = (size_t)(r0s - row0) * ld, qn = (size_t)NH * ns * HD; const long long sc = (long long)HPK * ns;
                        k_qhead<<<(unsigned)((qn + 255) / 256), 256>>>(pqr, Q16, NH, HD, s0, ns);
                        cbck(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nr, (int)sc, HD, &one, K16c + off, CUDA_R_16F, ld, HD, Q16, CUDA_R_16F, HD, sc * HD,
                                                        &zero, PS, CUDA_R_32F, nr, sc * nr, NKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
                        k_pf_softmax_h<<<NH * ns, 256>>>(PS, P16, nr, ctl, WIN, r0s, s0, 1024.f, ns);
                        cbck(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, (int)sc, nr, &back, V16c + off, CUDA_R_16F, ld, HD, P16, CUDA_R_16F, nr, sc * nr,
                                                        &zero, pqf, CUDA_R_32F, HD, sc * HD, NKV, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
                        k_ohead<<<(unsigned)((qn + 255) / 256), 256>>>(pqf, ATT16, NH, HD, s0, ns);
                    }
                    else { k_f2h<<<(unsigned)(((size_t)N * NH * HD + 255) / 256), 256>>>(pqr, Q16, (size_t)N * NH * HD); }
                    if (!SWA[il]) for (int h = 0; h < NH; h++) for (int s0 = 0; s0 < N; s0 += NS) {
                        const int g = h / (NH / NKV), ns = std::min(NS, N - s0); const size_t o = ((size_t)s0 * NH + h) * HD;
                        cbck(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, ns, HD, &one, K16c + (size_t)g * HD, CUDA_R_16F, ld, Q16 + o, CUDA_R_16F, NH * HD, &zero, PS, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
                        k_pf_softmax_h<<<ns, 256>>>(PS, P16, n, ctl, 0, row0, s0, 1024.f, 1 << 30);
                        cbck(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, ns, n, &back, V16c + (size_t)g * HD, CUDA_R_16F, ld, P16, CUDA_R_16F, n, &zero, pqf + o, CUDA_R_32F, NH * HD, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
                    }
                } else for (int h = 0; h < NH; h++) for (int s0 = 0; s0 < N; s0 += NS) {
                    const int g = h / (NH / NKV), ns = std::min(NS, N - s0); const size_t o = ((size_t)s0 * NH + h) * HD;
                    cbck(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, ns, HD, &one, Kc[il] + (size_t)g * HD, ld, pqr + o, NH * HD, &zero, PS, n), __LINE__);
                    k_pf_softmax<<<ns, 256>>>(PS, n, ctl, 0, row0, s0);
                    cbck(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, ns, n, &one, Vc[il] + (size_t)g * HD, ld, PS, n, &zero, pqf + o, NH * HD), __LINE__);
                }
                if (!(hp && SWA[il])) k_f2h<<<(unsigned)(((size_t)N * NH * HD + 255) / 256), 256>>>(pqf, ATT16, (size_t)N * NH * HD);
            }
            mark("attention over the cache");
            gm(O, ATT16, N, Y16);
            mark("attention output: unpack and multiply");
            const Ten &FG = tn(p + "ffn_gate.weight"), &FU = tn(p + "ffn_up.weight"), &FD = tn(p + "ffn_down.weight");
            const Ten &G = tn(p + "ffn_gate_inp.weight"), &GU = tn(p + "ffn_gate_up_exps.weight"), &DN = tn(p + "ffn_down_exps.weight");
            k_pf_vec1<<<N, 1024>>>(Y16, PX, tn(p + "post_attention_norm.weight").f(), tn(p + "ffn_norm.weight").f(), tn(p + "ffn_gate_inp.scale").f(), tn(p + "pre_ffw_norm_2.weight").f(),
                                  PAO, H1_16, PRIN, H2_16, E, EPS, 1.f / sqrtf((float)E));
            gm(FG, H1_16, N, G16); gm(FU, H1_16, N, U16);
            k_pf_geglu<<<(unsigned)(((size_t)N * FF + 255) / 256), 256>>>(G16, U16, FH16, (size_t)N * FF);
            gm(FD, FH16, N, Y1_16);
            mark("dense feed forward: unpack and multiply");
            // router in single precision, then the tokens of each expert side by side
            { const float one = 1.f, zero = 0.f; cbck(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, NE, N, E, &one, G.f(), E, PRIN, E, &zero, PLG, NE), __LINE__); }
            k_select<<<N, NE>>>(PLG, tn(p + "ffn_down_exps.scale").f(), psel, pwts, NE, NU);
            if (N <= PFS) {
                // short chunk: each token's experts straight from the stored weights, as in decoding
                k_h2f<<<(unsigned)(((size_t)N * E + 255) / 256), 256>>>(H2_16, ph2, (size_t)N * E);
                k_sums_rows<<<N, 1024>>>(ph2, E, pb32, pb16);
                Seg xp = seg(GU, 2, ph2, pb32, pb16, phh); xp.R = N * NU * FE; xp.FE = FE; xp.NU = NU; xp.sel = psel;
                launch(1, {xp});
                Seg xd = seg(DN, 3, phh, nullptr, nullptr, PY2); xd.R = N * DN.rows; xd.FE = FE; xd.NU = NU; xd.sel = psel; xd.wts = pwts;
                launch(1, {xd});
                mark("experts: decode kernels (short chunk)");
            } else {
                const int total = N * NU;
                hsel.resize(total); CK(cudaMemcpy(hsel.data(), psel, (size_t)total * 4, cudaMemcpyDeviceToHost));
                std::vector<int> cnt(NE, 0); for (int i = 0; i < total; i++) cnt[hsel[i]]++;
                std::vector<int> ord; for (int x = 0; x < NE; x++) if (cnt[x]) ord.push_back(x);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[a] != cnt[b] ? cnt[a] > cnt[b] : a < b; });
                const int KU = (int)ord.size();
                struct Run { int r0, len, cap, col0; }; std::vector<Run> runs;      // experts r0 .. r0+len-1 (in that order), cap columns each
                std::vector<int> colstart(NE, 0), rank(NE, -1);
                int ncol = 0, left = total;
                for (int i = 0; i < KU;) {
                    const int cap = cnt[ord[i]]; int len = 1, real = cap;
                    while (i + len < KU) {
                        const int c2 = cnt[ord[i + len]];
                        if (!(c2 * 4 >= cap * 3 || cap - c2 <= 48)) break;
                        if ((size_t)ncol + (size_t)(len + 1) * cap + (size_t)(left - real - c2) > CMAX) break;
                        real += c2; len++;
                    }
                    runs.push_back({i, len, cap, ncol});
                    for (int k = 0; k < len; k++) { colstart[ord[i + k]] = ncol + k * cap; rank[ord[i + k]] = i + k; }
                    ncol += len * cap; left -= real; i += len;
                }
                st_blk++; for (auto& r : runs) (r.len > 1 ? st_pad : st_loop)++; st_nmax += cnt[ord[0]]; st_used += KU; if (pfprof) { static long long s8 = 0, t8 = 0, s16 = 0, t16 = 0, nb = 0; for (int x : ord) { if (cnt[x] <= 8) { s8++; t8 += cnt[x]; } if (cnt[x] <= 16) { s16++; t16 += cnt[x]; } } nb++; if (nb % 60 == 0) printf("  small experts per block: %.1f with up to 8 tokens (%.1f tokens), %.1f with up to 16 (%.1f tokens)\n", (double)s8 / nb, (double)t8 / nb, (double)s16 / nb, (double)t16 / nb); }
                htokcol.assign(ncol, -1); hcolof.resize(total);
                { std::vector<int> fill(colstart); for (int i = 0; i < total; i++) { const int c = fill[hsel[i]]++; htokcol[c] = i / NU; hcolof[i] = c; } }
                CK(cudaMemcpy(ptokcol, htokcol.data(), (size_t)ncol * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pcolof, hcolof.data(), (size_t)total * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(pused, rank.data(), (size_t)NE * 4, cudaMemcpyHostToDevice));
                mark("router, pick, grouping on the host");
                k_pf_gather<<<(unsigned)(((size_t)ncol * E + 255) / 256), 256>>>(H2_16, ptokcol, XG16, E, (size_t)ncol);
                const float one = 1.f, zero = 0.f;
                deq(GU, true);
                mark("experts: unpack");
                for (auto& r : runs) {
                    const __half* A = W16 + (size_t)r.r0 * GU.rows * E;
                    if (r.len == 1) gemm16(A, GU.rows, E, XG16 + (size_t)r.col0 * E, r.cap, GUO16 + (size_t)r.col0 * GU.rows);
                    else cbck(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, GU.rows, r.cap, E, &one, A, CUDA_R_16F, E, (long long)GU.rows * E, XG16 + (size_t)r.col0 * E, CUDA_R_16F, E, (long long)r.cap * E,
                                                         &zero, GUO16 + (size_t)r.col0 * GU.rows, CUDA_R_16F, GU.rows, (long long)r.cap * GU.rows, r.len, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
                }
                k_pf_geglu_exp<<<(unsigned)(((size_t)ncol * FE + 255) / 256), 256>>>(GUO16, HH16, FE, (size_t)ncol);
                mark("experts: gate and up multiplies");
                deq(DN, true);
                mark("experts: unpack");
                for (auto& r : runs) {
                    const __half* A = W16 + (size_t)r.r0 * E * FE;
                    if (r.len == 1) gemm16(A, E, FE, HH16 + (size_t)r.col0 * FE, r.cap, YE16 + (size_t)r.col0 * E);
                    else cbck(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, E, r.cap, FE, &one, A, CUDA_R_16F, FE, (long long)E * FE, HH16 + (size_t)r.col0 * FE, CUDA_R_16F, FE, (long long)r.cap * FE,
                                                         &zero, YE16 + (size_t)r.col0 * E, CUDA_R_16F, E, (long long)r.cap * E, r.len, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__);
                }
                mark("experts: down multiplies");
                k_pf_scatter<<<(unsigned)(((size_t)N * E + 255) / 256), 256>>>(YE16, pcolof, pwts, PY2, N, NU, E);
            }
            k_pf_vec2<<<N, 1024>>>(Y1_16, PY2, tn(p + "post_ffw_norm_1.weight").f(), tn(p + "post_ffw_norm_2.weight").f(), tn(p + "post_ffw_norm.weight").f(), PAO,
                                  has(p + "layer_output_scale.weight") ? tn(p + "layer_output_scale.weight").f() : nullptr, PX, E, EPS);
            mark("vector work");
        }
    };
    // ---- prompt: chunks for all but the last token, which goes alone because its logits and exact state are needed
    auto set_cap = [&](int pos) { g_cap = std::min(CTX, (pos + 2 * 8 * MAXB + 255) / 256 * 256 + 256); };
    // top TOPK of the first `rows` logits rows, sorted, into tv3 / ti3
    auto topk_rows = [&](int rows) {
        if (V > 8192 * 32 || V % 2048) { printf("vocabulary size %d does not fit the top k stages\n", V); exit(1); }
        k_topk_stage<<<dim3(V / 2048, rows), 1024, 0, g_st>>>(logits, nullptr, V, 2048, tv1, ti1, V, 8192);
        k_topk_stage<<<dim3(4, rows), 1024, 0, g_st>>>(tv1, ti1, V / 2048 * TOPK, 2048, tv2, ti2, 8192, 256);
        k_topk_stage<<<dim3(1, rows), 1024, 0, g_st>>>(tv2, ti2, 4 * TOPK, 2048, tv3, ti3, 256, TOPK);
    };
    if (srv) {
        // ---------------------------------------------------------- library mode: serve commands until closed
        if (PF) pf_init();
        if (!alloc_ctx(ctx_arg)) return 1;
        if (PF) { std::vector<int> z(300, 0); prefill(z.data(), 300, 0); CK(cudaDeviceSynchronize()); }   // also loads every cuBLAS path once
        int pos = 0, spec_on = dman ? 1 : 0, ND = 2;
        if (const char* e = getenv("SPW_G4_ND")) ND = std::max(0, std::min(MAXB - 1, atoi(e)));
        long long st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t rng = 0x9E3779B97F4A7C15ull;
        struct G { cudaGraph_t gr; cudaGraphExec_t ge; int cap = 0; bool ok = false; } gs[MAXB], gt[MAXB], gcs[MAXB], gct[MAXB];
        // copy drafts: hist[p] is the token at position p (the pending one last); ngi maps three tokens to where they last ended
        std::vector<int> hist; std::unordered_map<uint64_t, std::array<int, 4>> ngi; int indexed = 0;
        int copy_on = (getenv("SPW_G4_COPY") && atoi(getenv("SPW_G4_COPY")) == 0) ? 0 : 1;
        const int CPMIN = getenv("SPW_G4_COPYMIN") ? std::max(3, atoi(getenv("SPW_G4_COPYMIN"))) : 5;
        auto key3 = [&](int q) { return ((uint64_t)(uint32_t)hist[q - 2] * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)hist[q - 1] << 24) ^ ((uint64_t)(uint32_t)hist[q] * 0xC2B2AE3D27D4EB4Full); };
        auto hist_cut = [&](int len) { if ((int)hist.size() > len) hist.resize(len); while ((int)hist.size() < len) hist.push_back(-1); if (indexed > len) { ngi.clear(); indexed = 0; } };
        auto find_copy = [&](int want) -> int {                       // where to copy from (the position matching the pending token), or -1
            const int L = (int)hist.size(); if (L < 8) return -1;
            for (int q = std::max(indexed, 2); q < L - 1; q++) { auto& a = ngi[key3(q)]; a[3] = a[2]; a[2] = a[1]; a[1] = a[0]; a[0] = q + 1; }
            indexed = std::max(indexed, L - 1);
            auto it = ngi.find(key3(L - 1)); if (it == ngi.end()) return -1;
            int best = -1, bl = 0;
            for (int v : it->second) {
                const int q = v - 1; if (q < 2 || q + want > L - 1) continue;
                bool okc = true; for (int j = 1; j <= want; j++) if (hist[q + j] < 0) okc = false;
                int ml = 0; while (ml < 32 && q - ml >= 0 && hist[q - ml] == hist[L - 1 - ml]) ml++;
                if (okc && ml > bl) { bl = ml; best = q; }
            }
            return bl >= CPMIN ? best : -1;
        };
        cudaStream_t sst; CK(cudaStreamCreate(&sst));
        std::vector<float> hv(M * TOPK); std::vector<int> hi(M * TOPK);
        auto softcap = [&](float v) { return CAP > 0 ? CAP * tanhf(v / CAP) : v; };
        auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0; };
        // same rules as the Qwen engines: candidates are the sorted top 64; temperature, min p, top p, then a draw
        auto sample = [&](const float* v, const int* id, const Cmd& c) {
            if (c.temp <= 0.f || c.top_k == 1) return id[0];
            const int k = c.top_k <= 0 ? TOPK : std::min(c.top_k, TOPK);
            double pr[TOPK], sum = 0;
            for (int i = 0; i < k; i++) { pr[i] = exp((double)(softcap(v[i]) - softcap(v[0])) / c.temp); sum += pr[i]; }
            int kk = k;
            if (c.min_p > 0.f) for (int i = 1; i < kk; i++) if (pr[i] < c.min_p * pr[0]) { kk = i; break; }
            if (c.top_p < 1.f) { double acc = 0; for (int i = 0; i < kk; i++) { acc += pr[i] / sum; if (acc >= c.top_p) { kk = i + 1; break; } } }
            double tot = 0; for (int i = 0; i < kk; i++) tot += pr[i];
            double r = rnd() * tot;
            for (int i = 0; i < kk; i++) { r -= pr[i]; if (r <= 0) return id[i]; }
            return id[kk - 1];
        };
        auto feed = [&](const int* fid, int n, bool want) -> int {
            if (n <= 0) return 0;
            if (pos + n + 2 * MAXB + 8 > CTX) { g_err = "context full"; return -2; }
            for (int i = 0; i < n; i++) if (fid[i] < 0 || fid[i] >= V) { g_err = "token id out of range"; return -3; }
            const int nb = want ? n - 1 : n; int done = 0;
            hist_cut(pos); hist.insert(hist.end(), fid, fid + n);
            if (PF && nb > 24) while (done < nb) {
                const int left = nb - done, cm = chunk_max(pos + done), chunks = (left + cm - 1) / cm, N = (left + chunks - 1) / chunks;
                prefill(fid + done, N, pos + done); done += N;
            }
            while (done < nb) {
                const int B = std::min(MAXB, nb - done);
                int c[5] = {0, 0, 0, 0, pos + done}; for (int b = 0; b < B; b++) c[b] = fid[done + b];
                CK(cudaMemcpy(ctl, c, sizeof c, cudaMemcpyHostToDevice));
                g_cap = (pos + done + B + ATT_T - 1) / ATT_T * ATT_T;
                wroom(pos + done, B);
                pass(B, false, false); done += B;
            }
            if (want) {
                const int c[5] = {fid[n - 1], 0, 0, 0, pos + n - 1}; CK(cudaMemcpy(ctl, c, sizeof c, cudaMemcpyHostToDevice));
                g_cap = (pos + n + ATT_T - 1) / ATT_T * ATT_T;
                wroom(pos + n - 1, 1);
                pass(1, true, false); topk_rows(1);
                CK(cudaMemcpy(srv->topv, tv3, TOPK * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(srv->topi, ti3, TOPK * 4, cudaMemcpyDeviceToHost));
            }
            CK(cudaDeviceSynchronize());
            pos += n;
            return 0;
        };
        auto generate = [&](Cmd& c) -> int {
            const bool greedy = c.temp <= 0.f || c.top_k == 1;
            if (c.seed) rng = c.seed * 0x9E3779B97F4A7C15ull | 1;
            auto halt = [&](int t) { bool s_ = false; for (int i = 0; i < c.n_stop; i++) if (c.stop[i] == t) s_ = true; if (c.cb && c.cb(t, c.user)) s_ = true; return s_; };
            int n = 0;
            if (c.n <= 0) return 0;
            int t = sample(srv->topv, srv->topi, c);                  // first token: from the logits of the last feed
            int cc[16]; memset(cc, 0, sizeof cc); cc[C_TOK] = t; cc[C_POS] = pos; cc[C_WBASE] = wbase;
            CK(cudaMemcpy(ctl, cc, sizeof cc, cudaMemcpyHostToDevice));
            c.out[n++] = t;
            hist_cut(pos); hist.push_back(t);
            bool stopped = halt(t) || n >= c.n;
            int cnt_prev = 0, cp_cool = 0, cp_fail = 0;
            while (!stopped) {
                if (pos + 2 * MAXB + 8 > CTX) { g_err = "context full"; break; }
                int nd = spec_on ? std::min(ND, c.n - n - 1) : 0; bool cp = false;
                if (cp_cool > 0) cp_cool--;
                else if (copy_on && c.n - n - 1 >= 1) {
                    const int want = std::min(MAXB - 1, c.n - n - 1), src = find_copy(want);
                    if (src >= 0) { cp = true; nd = want; CK(cudaMemcpy(ctl + C_TOK + 1, &hist[src + 1], (size_t)nd * 4, cudaMemcpyHostToDevice)); }
                }
                wroom(pos, nd + 1);
                G& g = cp ? (greedy ? gcs[nd] : gct[nd]) : (greedy ? gs[nd] : gt[nd]);
                if (!g.ok || pos + nd + 2 > g.cap) {
                    if (g.ok) { CK(cudaGraphExecDestroy(g.ge)); CK(cudaGraphDestroy(g.gr)); }
                    set_cap(pos);
                    g_st = sst;
                    CK(cudaStreamBeginCapture(sst, cudaStreamCaptureModeGlobal));
                    if (!cp) for (int k = 0; k < nd; k++) dstep(k);
                    pass(nd + 1, true, false);
                    if (greedy) pick(nd); else topk_rows(nd + 1);
                    CK(cudaStreamEndCapture(sst, &g.gr));
                    g_st = 0;
                    CK(cudaGraphInstantiate(&g.ge, g.gr, 0));
                    g.cap = g_cap; g.ok = true;
                }
                CK(cudaGraphLaunch(g.ge, sst));
                CK(cudaStreamSynchronize(sst));
                const int P = pos;                                    // slot 0 ran at P, the drafts after it
                int m = 0;
                if (greedy) {
                    CK(cudaMemcpy(cc, ctl, sizeof cc, cudaMemcpyDeviceToHost));
                    m = cc[C_CNT] - cnt_prev; cnt_prev = cc[C_CNT];
                    for (int j = 0; j < m; j++) {
                        const int tk = cc[C_OUT + j];
                        c.out[n++] = tk;
                        if (halt(tk) || n >= c.n) {                   // tk stays pending at P + 1 + j; what ran after it is dropped
                            if (j < m - 1) { const int fix[5] = {tk, 0, 0, 0, P + 1 + j}; CK(cudaMemcpy(ctl, fix, sizeof fix, cudaMemcpyHostToDevice)); }
                            stopped = true; m = j + 1; break;
                        }
                    }
                } else {
                    CK(cudaMemcpy(hv.data(), tv3, (size_t)(nd + 1) * TOPK * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hi.data(), ti3, (size_t)(nd + 1) * TOPK * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(cc, ctl, sizeof cc, cudaMemcpyDeviceToHost));
                    int tk = 0;
                    for (int j = 0; j <= nd; j++) {                   // a draft counts as kept when the draw at its position is that token
                        tk = sample(hv.data() + (size_t)j * TOPK, hi.data() + (size_t)j * TOPK, c);
                        c.out[n++] = tk; m = j + 1;
                        if (halt(tk) || n >= c.n) { stopped = true; break; }
                        if (j == nd || tk != cc[C_TOK + 1 + j]) break;
                    }
                    const int fix[7] = {tk, 0, 0, 0, P + m, 0, m - 1};
                    CK(cudaMemcpy(ctl, fix, sizeof fix, cudaMemcpyHostToDevice));
                }
                pos = P + m;
                for (int j = n - m; j < n; j++) hist.push_back(c.out[j]);
                if (cp) { st[2]++; if (m - 1 == nd) cp_fail = 0; else if (m - 1 <= 1 && !stopped) { cp_fail = std::min(cp_fail + 1, 5); cp_cool = 2 << cp_fail; } }
                if (nd) { st[4]++; st[5] += nd; st[6] += m - 1; st[7] += nd - (m - 1); } else st[3]++;
            }
            return n;
        };
        { cudaDeviceProp pr; cudaGetDeviceProperties(&pr, device); char buf[1024];
          snprintf(buf, sizeof buf, "{\"device\":%d,\"device_name\":\"%s\",\"ctx\":%d,\"n_vocab\":%d,\"layers\":%d,\"weights_gib\":%.3f,\"load_s\":%.2f,\"pos\":0,\"mtp\":%d}",
                   device, pr.name, CTX - 2 * MAXB - 8, V, NL, g_vram / 1073741824.0, std::chrono::duration<double>(hrc::now() - t0).count(), dman ? 1 : 0);
          std::lock_guard<std::mutex> lk(srv->m); srv->info = buf; srv->ctx = CTX - 2 * MAXB - 8; srv->n_vocab = V; srv->has_mtp = dman ? 1 : 0; srv->ready = true; }
        srv->cv.notify_all();
        for (;;) {
            Cmd* c;
            { std::unique_lock<std::mutex> lk(srv->m); srv->cv.wait(lk, [&] { return srv->cur != nullptr; }); c = srv->cur; }
            const int op = c->op;
            if (op == OP_FEED) c->ret = feed(c->ids, c->n, c->want != 0);
            else if (op == OP_GEN) c->ret = generate(*c);
            else if (op == OP_LOGITS) { CK(cudaMemcpy(c->fout, logits, (size_t)V * 4, cudaMemcpyDeviceToHost)); for (int i = 0; i < V; i++) c->fout[i] = softcap(c->fout[i]); c->ret = V; }
            else if (op == OP_SETPOS) {                                // back to an earlier position: the window caches must still hold what it reads
                const int a = std::max(0, c->a);
                if (a == 0) { pos = 0; wbase = 0; CK(cudaMemcpy(ctl + C_WBASE, &wbase, 4, cudaMemcpyHostToDevice)); c->ret = 0; }
                else if (wbase > std::max(0, a - WIN)) { g_err = "the window cache has moved past this position"; c->ret = -4; }
                else { pos = a; c->ret = 0; }
            }
            else if (op == OP_SPEC) { spec_on = (c->a & 2) && dman ? 1 : 0; copy_on = (c->a & 1) && !(getenv("SPW_G4_COPY") && atoi(getenv("SPW_G4_COPY")) == 0) ? 1 : 0; c->ret = 0; }
            else if (op == OP_STATS) { for (int i = 0; i < 8; i++) c->lout[i] = st[i]; c->ret = 0; }
            { std::lock_guard<std::mutex> lk(srv->m); srv->pos = pos; srv->cur = nullptr; srv->done = true; }
            srv->cv.notify_all();
            if (op == OP_CLOSE) break;
        }
        cudaDeviceSynchronize(); cudaDeviceReset();
        return 0;
    }
    if (!alloc_ctx(ctx_arg <= 0 ? 4096 : ctx_arg)) return 1;
    if ((int)ids.size() + 64 >= CTX) { printf("prompt of %zu tokens does not fit the context of %d\n", ids.size(), CTX); return 1; }
    auto tp0 = hrc::now();
    size_t pf_done = 0;
    if (PF && ids.size() > 24) {
        pf_init();
        { // one small multiply of each kind and shape class used later
            CK(cudaMemset(W16, 0, (size_t)E * 4096 * 2)); CK(cudaMemset(H16, 0, (size_t)64 * E * 2)); CK(cudaMemset(PRIN, 0, (size_t)64 * E * 4));
            gemm16(W16, 2048, E, H16, 64, Q16); gemm16(W16, 2048, E, H16, 1, Q16); gemm16(W16, E, 704, H16, 3, Q16);
            { const float o1 = 1.f, z0 = 0.f; cbck(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, 1408, 4, E, &o1, W16, CUDA_R_16F, E, (long long)1408 * E, H16, CUDA_R_16F, E, (long long)4 * E, &z0, Q16, CUDA_R_16F, 1408, (long long)4 * 1408, 2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), __LINE__); }
            const float one = 1.f, zero = 0.f; cbck(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, NE, 64, E, &one, tn("blk.0.ffn_gate_inp.weight").f(), E, PRIN, E, &zero, PLG, NE), __LINE__);
        }
        CK(cudaDeviceSynchronize());
        printf("prompt processing set up in %.3f s (once per start)\n", std::chrono::duration<double>(hrc::now() - tp0).count()); tp0 = hrc::now();
        while (pf_done + 1 < ids.size()) {                              // even chunks: a short tail would pay the per chunk costs again
            const size_t left = ids.size() - 1 - pf_done, cm = chunk_max((int)pf_done), chunks = (left + cm - 1) / cm; const int N = (int)((left + chunks - 1) / chunks);
            prefill(ids.data() + pf_done, N, (int)pf_done); pf_done += N;
        }
        CK(cudaDeviceSynchronize());
        if (pfprof && st_pad + st_loop) printf("  experts: per block %.1f batched calls and %.1f single ones; largest group %.0f tokens on average, %.0f of %d experts used\n", (double)st_pad / st_blk, (double)st_loop / st_blk, (double)st_nmax / st_blk, (double)st_used / st_blk, NE);
        if (pfprof) { double tot = 0; for (auto& e : pft) tot += e.second; for (auto& e : pft) printf("  %-44s %7.1f ms\n", e.first.c_str(), e.second); printf("  %-44s %7.1f ms\n", "together", tot); }
        printf("prompt: %zu tokens in chunks, half precision multiplies, %.3f s (%.0f tok/s)\n", pf_done, std::chrono::duration<double>(hrc::now() - tp0).count(), pf_done / std::chrono::duration<double>(hrc::now() - tp0).count());
    }
    for (size_t i = pf_done; i < ids.size();) {                       // batches of MAXB, the last token alone because its logits are needed
        const int left = (int)(ids.size() - i), B = left == 1 ? 1 : std::min(MAXB, left - 1);
        int c[5] = {0, 0, 0, 0, (int)i}; for (int b = 0; b < B; b++) c[b] = ids[i + b];
        CK(cudaMemcpy(ctl, c, sizeof c, cudaMemcpyHostToDevice));
        g_cap = (int)((i + B + ATT_T - 1) / ATT_T * ATT_T);
        wroom((int)i, B);
        pass(B, left == 1, left == 1 && dump);
        i += B;
    }
    CK(cudaDeviceSynchronize());
    printf("prompt: %zu tokens in %.2f s (%.0f tok/s)\n", ids.size(), std::chrono::duration<double>(hrc::now() - tp0).count(), ids.size() / std::chrono::duration<double>(hrc::now() - tp0).count());
    set_cap((int)ids.size());
    CK(cudaDeviceSynchronize());
    fetch_logits();
    if (dump) {
        FILE* d = fopen(dump, "wb");
        fwrite(dumpv.data(), 4, dumpv.size(), d); fwrite(hl.data(), 4, hl.size(), d); fclose(d);
        printf("dump: %zu block vectors and %d logits -> %s\n", dumpv.size() / E, V, dump);
    }
    pick(0);                                                          // first generated token: slot 0, position = prompt length
    CK(cudaDeviceSynchronize());
    // the state every run below starts from
    std::vector<int> ctl0(64); std::vector<float> h0(E);
    CK(cudaMemcpy(ctl0.data(), ctl, 64 * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h0.data(), h, (size_t)E * 4, cudaMemcpyDeviceToHost));
    auto restore = [&]() { if (wbase != ctl0[C_WBASE]) { printf("the window cache has moved on; this run cannot be repeated from the prompt\n"); exit(1); } CK(cudaMemcpy(ctl, ctl0.data(), 64 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(h, h0.data(), (size_t)E * 4, cudaMemcpyHostToDevice)); };
    if (gen > 0) {
        top5(hl, "step", 0);
        std::vector<int> outs; outs.push_back(ctl0[C_TOK]);
        for (int g = 1; g < gen; g++) {
            set_cap((int)ids.size() + g); wroom((int)ids.size() + g, 1); pass(1, true, false); CK(cudaDeviceSynchronize()); fetch_logits(); top5(hl, "step", g);
            pick(0); CK(cudaDeviceSynchronize());
            int t; CK(cudaMemcpy(&t, ctl, 4, cudaMemcpyDeviceToHost)); outs.push_back(t);
        }
        printf("ids:"); for (int v : outs) printf(" %d", v); printf("\n");
        restore(); set_cap((int)ids.size());
    }
    if (dman && ddump) {                                              // first draft step, for tools/g4_draft_cmp.py
        dstep(0); CK(cudaDeviceSynchronize());
        std::vector<float> dl(V), dn(E);
        CK(cudaMemcpy(dl.data(), dlog, (size_t)V * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(dn.data(), dh, (size_t)E * 4, cudaMemcpyDeviceToHost));
        top5(dl, "draft step", 0);
        FILE* d = fopen(ddump, "wb"); fwrite(dl.data(), 4, dl.size(), d); fwrite(dn.data(), 4, dn.size(), d); fclose(d);
        restore();
    }
    if (parts) {
        // code 0: one draft step. 1..4: a pass over that many tokens with its picks. 5: a pass over one token without the output matrix.
        printf("part                               ms   kernels\n");
        for (int code = 0; code <= 5; code++) {
            if (code == 0 && !dman) continue;
            restore(); set_cap((int)ids.size());
            cudaStream_t st; CK(cudaStreamCreate(&st));
            cudaGraph_t gr; cudaGraphExec_t ge;
            g_st = st;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            if (code == 0) dstep(0); else if (code == 5) pass(1, false, false); else { pass(code, true, false); pick(code - 1); }
            CK(cudaStreamEndCapture(st, &gr));
            g_st = 0;
            CK(cudaGraphInstantiate(&ge, gr, 0));
            size_t nodes = 0; cudaGraphGetNodes(gr, nullptr, &nodes);
            for (int i = 0; i < 5; i++) CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            auto b0 = hrc::now();
            for (int i = 0; i < 40; i++) CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            const double ms = std::chrono::duration<double, std::milli>(hrc::now() - b0).count() / 40;
            const char* names[6] = {"one draft step", "pass over 1 token", "pass over 2 tokens", "pass over 3 tokens", "pass over 4 tokens", "pass over 1 token, no output"};
            printf("%-30s %7.3f  %7zu\n", names[code], ms, nodes); fflush(stdout);
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); CK(cudaStreamDestroy(st));
        }
        restore();
    }
    if (bench > 8) {
        // every cycle is one captured graph: ND draft steps, one pass over ND + 1 tokens, the picks, the accept kernel
        std::vector<int> plain;
        printf("drafts  tok/s   ms/token  ms/cycle  tokens/cycle  drafts kept  kernels  same tokens as no drafts\n");
        for (int nd : nds) {
            if (nd < 0 || nd > MAXB - 1 || (nd > 0 && !dman)) { printf("%6d  skipped (needs --draft, at most %d)\n", nd, MAXB - 1); continue; }
            restore(); set_cap((int)ids.size());
            cudaStream_t st; CK(cudaStreamCreate(&st));
            cudaGraph_t gr; cudaGraphExec_t ge; size_t nodes = 0; int recaptures = 0;
            auto capture = [&]() {
                g_st = st;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int k = 0; k < nd; k++) dstep(k);
                pass(nd + 1, true, false);
                pick(nd);
                CK(cudaStreamEndCapture(st, &gr));
                g_st = 0;
                CK(cudaGraphInstantiate(&ge, gr, 0));
                cudaGraphGetNodes(gr, nullptr, &nodes);
            };
            capture();
            int c[64]; int warm_cnt = 0, warm_cyc = 0, prev_cnt = ctl0[C_CNT], prev_cyc = ctl0[C_CYC], end_at = -1; bool warmed = false; double frac = 1;
            auto b0 = hrc::now(), t_prev = b0, t_end = b0;
            for (;;) {
                for (int i = 0; i < 8; i++) CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaMemcpy(c, ctl, 64 * 4, cudaMemcpyDeviceToHost));
                wroom(c[C_POS], 8 * MAXB);
                const auto now = hrc::now();
                if (!eos.empty() || c[C_CNT] >= bench) {                 // look for an end token, or the token limit, in what this chunk added
                    std::vector<int> part(c[C_CNT] - prev_cnt); CK(cudaMemcpy(part.data(), outtok + prev_cnt, part.size() * 4, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < part.size() && end_at < 0; i++) {
                        if (std::find(eos.begin(), eos.end(), part[i]) != eos.end() || prev_cnt + (int)i + 1 >= bench) end_at = prev_cnt + (int)i + 1;
                    }
                }
                if (end_at >= 0) { frac = (double)(end_at - prev_cnt) / std::max(1, c[C_CNT] - prev_cnt); t_end = now; break; }
                if (!warmed) { warmed = true; warm_cnt = c[C_CNT]; warm_cyc = c[C_CYC]; b0 = now; }
                prev_cnt = c[C_CNT]; prev_cyc = c[C_CYC]; t_prev = now;
                if (c[C_POS] + 8 * MAXB + 8 >= CTX || c[C_CNT] + 8 * MAXB >= CAPTOK) { end_at = c[C_CNT]; t_end = now; frac = 1; break; }
                if (c[C_POS] + 2 * 8 * MAXB >= g_cap && g_cap < CTX) { CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); set_cap(c[C_POS]); capture(); recaptures++; }
            }
            // the last chunk counts in proportion to the tokens of it that were used
            const double ms = std::chrono::duration<double, std::milli>(t_prev - b0).count() + frac * std::chrono::duration<double, std::milli>(t_end - t_prev).count();
            const int ntok = end_at - warm_cnt; const double ncyc = (prev_cyc - warm_cyc) + frac * (c[C_CYC] - prev_cyc);
            std::vector<int> got(end_at); CK(cudaMemcpy(got.data(), outtok, (size_t)end_at * 4, cudaMemcpyDeviceToHost));
            std::string same = "(this is it)";
            if (nd == 0 && plain.empty()) plain = got;
            else if (!plain.empty()) {
                const size_t n = std::min(plain.size(), got.size()); size_t i = 0;
                while (i < n && plain[i] == got[i]) i++;
                same = i == n ? "yes, all " + std::to_string(n) + (got.size() != plain.size() ? " in common" : "") : "NO, first difference at token " + std::to_string(i);
            } else same = "(no plain run to compare)";
            if (ntok < 8 || !warmed) { printf("%6d  too few tokens after the warm up to time (%d)\n", nd, ntok); CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); CK(cudaStreamDestroy(st)); continue; }
            printf("%6d  %6.1f  %8.3f  %8.3f  %12.2f  %10.0f%%  %7zu  %s  (%d tokens)\n", nd, ntok / ms * 1000.0, ms / ntok, ms / ncyc, (double)ntok / ncyc,
                   nd ? 100.0 * (c[C_ACC] - ctl0[C_ACC]) / ((double)(c[C_CYC] - ctl0[C_CYC]) * nd) : 0.0, nodes, same.c_str(), end_at - ctl0[C_CNT] + 1);
            if (recaptures) printf("        (graph captured again %d times as the context grew; that time is included)\n", recaptures);
            if (nd == nds[0] && outf) { FILE* fo = fopen(outf, "w"); for (size_t i = 0; i < got.size(); i++) fprintf(fo, i ? ",%d" : "%d", got[i]); fprintf(fo, "\n"); fclose(fo); }
            if (nd == nds[0]) { printf("ids:"); for (size_t i = 0; i < got.size() && i < 24; i++) printf(" %d", got[i]); printf("\n"); }
            fflush(stdout);
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); CK(cudaStreamDestroy(st));
        }
    }
    return 0;
}

#ifndef G4_DLL
int main(int argc, char** argv) { return engine_main(argc, argv, nullptr); }
#else
// ---------------------------------------------------------------- the calls the native runtime uses (spillway/native/engine.py)
static int call(Server* s, Cmd& c) {
    std::unique_lock<std::mutex> lk(s->m);
    s->done = false; s->cur = &c;
    s->cv.notify_all();
    s->cv.wait(lk, [&] { return s->done; });
    return c.ret;
}
SPW_API const char* spw_last_error() { return g_err.c_str(); }
// path: the tensor manifest (tools/g4_manifest.py). SPW_G4_DRAFT: manifest of the draft head, if any.
SPW_API void* spw_open(const char* path, int ctx, int device) {
    Server* s = new Server();
    s->args = {"g4", path, "--device", std::to_string(device), "--ctx", std::to_string(ctx)};
    if (const char* d = getenv("SPW_G4_DRAFT")) if (*d) { s->args.push_back("--draft"); s->args.push_back(d); }
    s->th = std::thread([s]() {
        std::vector<char*> av; for (auto& a : s->args) av.push_back(&a[0]);
        const int rc = engine_main((int)av.size(), av.data(), s);
        if (rc != 0 || !s->ready) { std::lock_guard<std::mutex> lk(s->m); s->failed = true; }
        s->cv.notify_all();
    });
    { std::unique_lock<std::mutex> lk(s->m); s->cv.wait(lk, [&] { return s->ready || s->failed; }); }
    if (s->failed) { s->th.join(); delete s; if (g_err.empty()) g_err = "the Gemma 4 engine did not start (its messages are on the console)"; return nullptr; }
    return s;
}
SPW_API int spw_info(void* h, char* buf, int n) { Server* s = (Server*)h; return snprintf(buf, n, "%s", s->info.c_str()); }
SPW_API int spw_pos(void* h) { return ((Server*)h)->pos; }
SPW_API int spw_reset(void* h) { Cmd c; c.op = OP_SETPOS; c.a = 0; return call((Server*)h, c); }
SPW_API int spw_feed(void* h, const int* ids, int n, int want_logits) { Cmd c; c.op = OP_FEED; c.ids = ids; c.n = n; c.want = want_logits; return call((Server*)h, c); }
SPW_API int spw_topk(void* h, float* vals, int* ids, int k) {
    Server* s = (Server*)h; k = std::min(k, TOPK);
    memcpy(vals, s->topv, (size_t)k * 4); memcpy(ids, s->topi, (size_t)k * 4);
    return k;
}
SPW_API int spw_logits(void* h, float* out) { Cmd c; c.op = OP_LOGITS; c.fout = out; return call((Server*)h, c); }
SPW_API int spw_generate(void* h, int n_max, float temp, int top_k, float top_p, float min_p, unsigned long long seed,
                         const int* stop, int n_stop, int* out, spw_token_cb cb, void* user) {
    Cmd c; c.op = OP_GEN; c.n = n_max; c.temp = temp; c.top_k = top_k; c.top_p = top_p; c.min_p = min_p; c.seed = seed; c.stop = stop; c.n_stop = n_stop; c.out = out; c.cb = cb; c.user = user;
    return call((Server*)h, c);
}
// Attention only: a checkpoint is a position. The cache below it stays valid as long as the caller only restores a
// checkpoint whose tokens are a prefix of what it feeds next (the runtime guarantees that).
SPW_API int spw_checkpoint(void* h, int slot) { Server* s = (Server*)h; if (slot < 0 || slot >= 4) { g_err = "bad slot"; return -1; } s->ck[slot] = s->pos; return 0; }
SPW_API int spw_restore(void* h, int slot) { Server* s = (Server*)h; if (slot < 0 || slot >= 4) { g_err = "bad slot"; return -1; } Cmd c; c.op = OP_SETPOS; c.a = s->ck[slot]; return call(s, c); }
SPW_API void spw_set_batch(void*, int) {}
SPW_API void spw_set_spec(void* h, int mode, int) { Cmd c; c.op = OP_SPEC; c.a = mode; call((Server*)h, c); }
SPW_API void spw_spec_stats(void* h, long long* v) { Cmd c; c.op = OP_STATS; c.lout = v; call((Server*)h, c); }
SPW_API int spw_has_mtp(void* h) { return ((Server*)h)->has_mtp; }
SPW_API int spw_store_add(void*, const int*, int) { return 0; }          // no draft store in this engine yet
SPW_API void spw_store_clear(void*) {}
SPW_API void spw_store_stats(void*, long long* v, int) { for (int i = 0; i < 4; i++) v[i] = 0; }
SPW_API void spw_close(void* h) { Server* s = (Server*)h; Cmd c; c.op = OP_CLOSE; call(s, c); s->th.join(); delete s; }
#endif
