// Spillway native engine for Nemotron 3.5 Bolt (nemotron_h_moe): state space blocks, attention blocks without
// position encoding, and feed forward blocks with experts in a latent space plus a shared expert.
// Step 6: up to 8 tokens per pass. Weights are decoded once per pass for all tokens; the state space blocks keep
// their state as of the last accepted token and are brought forward after each pass by the number of tokens kept.
// usage: nemo_engine MANIFEST --ids 1,2,3 [--gen N] [--oracle 0,1,3,7] [--chunk 8] [--dump FILE] [--device 1] [--ctx 4096] [--wscale 5]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <algorithm>
#include <initializer_list>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <random>
#include <numeric>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "nemo_tables.h"

#ifdef NEMO_DLL                                                        // the library reports errors to its caller; the test program stops
#include <stdexcept>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { char b_[256]; snprintf(b_, sizeof b_, "CUDA error %s at line %d", cudaGetErrorString(e_), __LINE__); throw std::runtime_error(b_); } } while (0)
#define DIE() throw std::runtime_error("the engine stopped on an internal error (its message is on the console)")
#else
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define DIE() exit(1)
#endif
static const int T_F32 = 0, T_Q80 = 8, T_IQ2 = 16, T_BF16 = 30, T_NV4 = 40, MAXB = 8, PB = 8, GRING = 512, DRING = 2048;   // DRING: positions kept in the drafter's caches   // PB: tokens per pass in a prompt chunk
// control block on the device: slot 0 is the pending token, slots 1.. are drafts; position of slot 0; tokens picked so
// far; the model's pick after each slot; drafts kept last cycle; tokens the state space blocks still have to take in
enum { C_TOK = 0, C_POS = 8, C_CNT = 9, C_OUT = 10, C_ACC = 18, C_NCOMMIT = 19, C_CYC = 20, C_ACCSUM = 21, C_ND = 22, C_NSTOP = 23, C_STOP = 24 };
typedef std::chrono::high_resolution_clock hrc;

struct Ten {
    int type = -1, rows = 0, cols = 0, ne = 1; size_t off = 0, nbytes = 0; uint8_t* d = nullptr;
    const float* f() const { return (const float*)d; }
    size_t rowb() const { return type == T_BF16 ? (size_t)cols * 2 : type == T_Q80 ? (size_t)cols / 32 * 34 : type == T_NV4 ? (size_t)cols / 64 * 36 : type == T_IQ2 ? (size_t)cols / 256 * 66 : (size_t)cols * 4; }
};
static std::map<std::string, Ten> TT;
static std::map<std::string, double> KV;
static cudaStream_t g_st = 0;
// device memory in 64 MiB chunks (zeroed); requests over 32 MiB get their own allocation
struct Arena {
    uint8_t* cur = nullptr; size_t left = 0;
    uint8_t* get(size_t n) {
        n = (n + 255) & ~(size_t)255; uint8_t* p;
        if (n > ((size_t)32 << 20)) { CK(cudaMalloc(&p, n)); CK(cudaMemset(p, 0, n)); return p; }
        if (n > left) { left = (size_t)64 << 20; CK(cudaMalloc(&cur, left)); CK(cudaMemset(cur, 0, left)); }
        p = cur; cur += n; left -= n; return p;
    }
};
static Arena g_ar;

// ---------------------------------------------------------------- stored weights
// One warp per output row; each lane takes a fixed share of every block of the row.
//   Q8_0   (32 values, 34 bytes): lane l takes value l.
//   NVFP4  (64 values, 36 bytes; rows are a multiple of 256 long): lane l takes one 32 bit word of nibbles, 8 values.
//   IQ2_XXS (256 values, 66 bytes): lane l takes grid entry l%4 of group l/4, 8 values.
__device__ __forceinline__ float ue4m3(uint32_t x) {                  // unsigned E4M3 scale of an NVFP4 sub block, times 0.5
    const uint32_t e = (x >> 3) & 15, m = x & 7;
    if (x == 0 || x == 0x7F) return 0.f;
    return e == 0 ? (float)m * (1.f / 1024.f) : __uint_as_float(((e + 119) << 23) | (m << 20));
}
__device__ __forceinline__ float e2m1(uint32_t n) {                   // 0, 1, 2, 3, 4, 6, 8, 12 with a sign bit
    const float mag = (float)((uint32_t)(0x0C08060403020100ull >> (8 * (n & 7))) & 0xFF);
    return (n & 8) ? -mag : mag;
}
// a[t] = row . x[t] for NB tokens (x[t] starts at x + t * xt), the weights decoded once
template <int NB> __device__ __forceinline__ void rows_f(int type, const uint8_t* rp, const float* x, int xt, int cols, int lane, float* a) {
    for (int t = 0; t < NB; t++) a[t] = 0.f;
    if (type == T_Q80) {
        for (int b = 0; b < (cols >> 5); b++) {
            const uint8_t* bp = rp + (size_t)b * 34; const float w = __half2float(*(const __half*)bp) * (float)(int8_t)bp[2 + lane]; const int i = (b << 5) + lane;
            for (int t = 0; t < NB; t++) a[t] += w * x[(size_t)t * xt + i];
        }
    } else if (type == T_NV4) {
        const int blk = lane >> 3, wd = lane & 7, s = wd >> 1, j0 = (wd & 1) << 2;
        for (int it = 0; it < (cols >> 8); it++) {
            const uint8_t* bp = rp + (size_t)(it * 4 + blk) * 36;
            const uint32_t sw = *(const uint32_t*)bp, qw = *(const uint32_t*)(bp + 4 + wd * 4);
            const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const int e0 = (it << 8) + (blk << 6) + (s << 4) + j0;
            float w[8];
            for (int k = 0; k < 4; k++) { const uint32_t by = (qw >> (8 * k)) & 0xFF; w[k] = sc * e2m1(by & 15); w[k + 4] = sc * e2m1(by >> 4); }
            for (int t = 0; t < NB; t++) {
                const float* xb = x + (size_t)t * xt + e0;
                a[t] += w[0] * xb[0] + w[1] * xb[1] + w[2] * xb[2] + w[3] * xb[3] + w[4] * xb[8] + w[5] * xb[9] + w[6] * xb[10] + w[7] * xb[11];
            }
        }
    } else if (type == T_BF16) {                                       // the upper half of a float
        for (int i = lane; i < cols; i += 32) { const float w = __uint_as_float((uint32_t)((const uint16_t*)rp)[i] << 16); for (int t = 0; t < NB; t++) a[t] += w * x[(size_t)t * xt + i]; }
    } else {
        for (int i = lane; i < cols; i += 32) { const float w = ((const float*)rp)[i]; for (int t = 0; t < NB; t++) a[t] += w * x[(size_t)t * xt + i]; }
    }
}
#define NEMO_PTAIL 1
// ---- integer inputs: value = integer * scale of its block of 32. xb is 16 (shorts, two way dot product) or 8 (bytes,
// four way dot product). 8 weights as two words of signed bytes w0 (inputs e .. e+3) and w1 (inputs e+4 .. e+7).
__device__ __forceinline__ int dot8(const void* xq, int xb, size_t e, int w0, int w1) {
    if (xb == 8) { const int* xw = (const int*)((const signed char*)xq + e); return __dp4a(xw[1], w1, __dp4a(xw[0], w0, 0)); }
    const int* xw = (const int*)((const short*)xq + e);
    return __dp2a_hi(xw[3], w1, __dp2a_lo(xw[2], w1, __dp2a_hi(xw[1], w0, __dp2a_lo(xw[0], w0, 0))));
}
// four 4 bit codes (one per byte) -> four signed bytes: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives
__device__ __forceinline__ int dec4(uint32_t c) {
    const uint32_t m = c & 0x07070707u, b0 = m & 0x01010101u, b1 = (m >> 1) & 0x01010101u, b2 = (m >> 2) & 0x01010101u, t1 = b2 & b1;
    const uint32_t v = m + (b2 & b0) + 2 * t1 + 2 * (t1 & b0), sb = ((c >> 3) & 0x01010101u) & (b0 | b1 | b2), mask = sb * 0xFFu;
    return (int)((v ^ mask) + sb);
}
// a[t] = row . x[t] for NB tokens, integer inputs: xq[t] at t * xt values, sx[t] at t * (xt / 32). Rows are a multiple of 256 long.
template <int NB, int XW> __device__ __forceinline__ void rows_i(int type, const uint8_t* rp, const void* xq, int xb, const float* sx, int xt, int cols, int lane, float* a) {
    for (int t = 0; t < NB; t++) a[t] = 0.f;
    const int st = xt >> 5;
    xb = XW;                                                           // known at compile time: no test inside the inner loops
    if (type == T_IQ2) {                                               // lane: grid entry l of group lane / 4, 8 weights
        const int l = lane & 3;
        for (int b = 0; b < (cols >> 8); b++) {
            const uint8_t* bp = rp + (size_t)b * 66; const uint16_t* qq = (const uint16_t*)(bp + 2 + (lane >> 2) * 8);
            const uint32_t a1 = (uint32_t)qq[2] | ((uint32_t)qq[3] << 16), idx = ((uint32_t)qq[l >> 1] >> (8 * (l & 1))) & 0xFF;
            const uint32_t s7 = (a1 >> (7 * l)) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
            const unsigned long long g = GRID[idx];
            // sign bits -> byte masks; a negative weight byte is (g ^ 0xFF) + 1 (the grid has no zero, so no carry leaves the byte)
            const uint32_t m0 = (((sg & 15) * 0x00204081u) & 0x01010101u) * 0xFFu, m1 = (((sg >> 4) * 0x00204081u) & 0x01010101u) * 0xFFu;
            const int w0 = (int)((((uint32_t)g) ^ m0) + (m0 & 0x01010101u)), w1 = (int)((((uint32_t)(g >> 32)) ^ m1) + (m1 & 0x01010101u));
            const float db = __half2float(*(const __half*)bp) * (0.5f + (float)(a1 >> 28)) * 0.25f; const int e = (b << 8) + (lane << 3), sb = (b << 3) + (lane >> 2);
            for (int t = 0; t < NB; t++) a[t] += db * sx[t * st + sb] * (float)dot8(xq, xb, (size_t)t * xt + e, w0, w1);
        }
    } else if (type == T_NV4) {                                        // lane: one word of nibbles of one of four blocks: low nibbles e .. e+3, high e+8 .. e+11
        const int blk = lane >> 3, wd = lane & 7, s = wd >> 1, j0 = (wd & 1) << 2;
        for (int it = 0; it < (cols >> 8); it++) {
            const uint8_t* bp = rp + (size_t)(it * 4 + blk) * 36; const uint32_t sw = *(const uint32_t*)bp, qw = *(const uint32_t*)(bp + 4 + wd * 4);
            const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const int e = (it << 8) + (blk << 6) + (s << 4) + j0;
            const int wl = dec4(qw & 0x0F0F0F0Fu), wh = dec4((qw >> 4) & 0x0F0F0F0Fu);
            for (int t = 0; t < NB; t++) {
                int sm;
                if (xb == 8) { const signed char* xp = (const signed char*)xq + (size_t)t * xt + e; sm = __dp4a(*(const int*)(xp + 8), wh, __dp4a(*(const int*)xp, wl, 0)); }
                else { const int* xw = (const int*)((const short*)xq + (size_t)t * xt + e); sm = __dp2a_hi(xw[5], wh, __dp2a_lo(xw[4], wh, __dp2a_hi(xw[1], wl, __dp2a_lo(xw[0], wl, 0)))); }
                a[t] += sc * sx[t * st + (e >> 5)] * (float)sm;
            }
        }
    } else {                                                           // Q8_0, lane: 8 weights (word pair lane % 4) of one of eight blocks
        const int k = lane & 3;
        for (int it = 0; it < (cols >> 8); it++) {
            const int blk = it * 8 + (lane >> 2); const uint8_t* bp = rp + (size_t)blk * 34; const uint16_t* u = (const uint16_t*)(bp + 2 + 8 * k);
            const int w0 = (int)((uint32_t)u[0] | ((uint32_t)u[1] << 16)), w1 = (int)((uint32_t)u[2] | ((uint32_t)u[3] << 16));
            const float d = __half2float(*(const __half*)bp); const int e = (blk << 5) + (k << 3);
            for (int t = 0; t < NB; t++) a[t] += d * sx[t * st + blk] * (float)dot8(xq, xb, (size_t)t * xt + e, w0, w1);
        }
    }
}
__device__ __forceinline__ float bsum(float* red, float v) {            // sum of v over the block
    red[threadIdx.x] = v; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    const float t = red[0]; __syncthreads();
    return t;
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

// ---------------------------------------------------------------- matrix launches
// A launch runs up to three matrices (segments), one warp per output row.
// mode 0: a matrix times NB token vectors. post: 0 stored at y[t * yt + r]; 1 squared ReLU; 2 state space input
//         (z stored, dt stored, a conv channel goes through the convolution over the tokens); 3 into the attention
//         cache at position ctl[C_POS] + t.
// mode 1: expert rows. Row r is row r % R of expert sel[r / R]; slot r / R belongs to token (r / R) / i0. Squared ReLU.
// mode 2: experts down. Row r is row r % R for token r / R: the weighted sum over that token's i0 experts.
struct Seg { const uint8_t* W; const float* x; const void* xq; const float* sx; float* y; float* y2; const int* sel; const float* p0; float* p1; const float* p2; const float* p3; float* p4;
             const int* ctl; size_t rowb; int type, mode, R, cols, nrows, xt, yt, post, i0, i1, i2, i3, xb; float scale; };
struct Job { Seg s[3]; int n; };
template <int NB, int XW> __global__ void k_job(const Job J) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    int si = 0; while (si < J.n && r >= J.s[si].nrows) { r -= J.s[si].nrows; si++; }
    if (si >= J.n) return;
    const Seg& S = J.s[si];
    if (S.mode == 0) {
        float a[NB];
        const uint8_t* rp = S.W + (size_t)r * S.rowb;
        if (S.xq) rows_i<NB, XW>(S.type, rp, S.xq, S.xb, S.sx, S.xt, S.cols, lane, a); else rows_f<NB>(S.type, rp, S.x, S.xt, S.cols, lane, a);
        for (int t = 0; t < NB; t++) for (int o = 16; o; o >>= 1) a[t] += __shfl_xor_sync(0xffffffff, a[t], o);
#ifdef NEMO_PTAIL
        if (lane && !(S.post == 2 && lane < NB)) return;
#else
        if (lane) return;
#endif
        for (int t = 0; t < NB; t++) a[t] *= S.scale;
        if (S.post == 0) { for (int t = 0; t < NB; t++) S.y[(size_t)t * S.yt + r] = a[t]; }
        else if (S.post == 1) { for (int t = 0; t < NB; t++) { const float v = fmaxf(a[t], 0.f); S.y[(size_t)t * S.yt + r] = v * v; } }
        else if (S.post == 3) { const int pos = S.ctl[C_POS]; for (int t = 0; t < NB; t++) { const int pp = S.i0 ? (pos + t) % S.i0 : pos + t; ((__half*)S.y)[(size_t)pp * S.R + r] = __float2half(a[t]); } }   // caches are half precision; i0: ring size
        else {
            const int DI = S.i0, CH = S.i1, KC = S.i2, NHS = S.i3;
            if (r < DI) { if (lane == 0) for (int t = 0; t < NB; t++) S.y[(size_t)t * S.yt + r] = a[t]; }
            else if (r >= DI + CH) { if (lane == 0) for (int t = 0; t < NB; t++) S.p4[t * NHS + (r - DI - CH)] = a[t]; }
#ifdef NEMO_PTAIL
            else {                                                     // lane t: token t. Rows of this pass come from a[], older rows from the state
                const int c = r - DI, tk = lane; float* st = S.p1; const float* cw = S.p2 + (size_t)c * KC;
                float mine = 0.f; for (int k = 0; k < NB; k++) if (k == tk) mine = a[k];
                st[(size_t)(KC - 1 + tk) * CH + c] = mine;
                float sum = S.p3[c];
                for (int i = 0; i < KC; i++) {
                    const int tt = tk + i - (KC - 1); float v = 0.f;
                    if (tt >= 0) { for (int k = 0; k < NB; k++) if (k == tt) v = a[k]; } else v = st[(size_t)(tk + i) * CH + c];
                    sum += v * cw[i];
                }
                S.y2[(size_t)tk * CH + c] = silu(sum);
            }
#else
            else {                                                     // channel c: rows 0..KC-2 of st are the state, then this pass's rows
                const int c = r - DI; float* st = S.p1; const float* cw = S.p2 + (size_t)c * KC;
                for (int t = 0; t < NB; t++) st[(size_t)(KC - 1 + t) * CH + c] = a[t];
                for (int t = 0; t < NB; t++) {
                    float sum = S.p3[c];
                    for (int i = 0; i < KC; i++) sum += st[(size_t)(t + i) * CH + c] * cw[i];
                    S.y2[(size_t)t * CH + c] = silu(sum);
                }
            }
#endif
        }
        return;
    }
    if (S.mode == 3) {                                                 // expert rows for a group of NB tokens that picked the same expert
        const int g = r / S.R, rr = r - g * S.R; const uint8_t* rp = S.W + ((size_t)S.sel[g] * S.R + rr) * S.rowb; float a[NB];
        rows_i<NB, XW>(S.type, rp, (const char*)S.xq + (size_t)g * NB * S.xt * (S.xb >> 3), S.xb, S.sx + (size_t)g * NB * (S.xt >> 5), S.xt, S.cols, lane, a);
        for (int t = 0; t < NB; t++) for (int o = 16; o; o >>= 1) a[t] += __shfl_xor_sync(0xffffffff, a[t], o);
        if (lane) return;
        for (int t = 0; t < NB; t++) { float v = a[t]; if (S.post == 1) { v = fmaxf(v, 0.f); v *= v; } S.y[((size_t)g * NB + t) * S.R + rr] = v; }
        return;
    }
    float a = 0.f;
    if (S.mode == 1) {
        const int slot = r / S.R, rr = r - slot * S.R, tk = slot / S.i0; const uint8_t* rp = S.W + ((size_t)S.sel[slot] * S.R + rr) * S.rowb;
        if (S.xq) rows_i<1, XW>(S.type, rp, (const char*)S.xq + (size_t)tk * S.xt * (S.xb >> 3), S.xb, S.sx + tk * (S.xt >> 5), S.xt, S.cols, lane, &a); else rows_f<1>(S.type, rp, S.x + (size_t)tk * S.xt, S.xt, S.cols, lane, &a);
    } else {
        const int tk = r / S.R, rr = r - tk * S.R;
        for (int e = 0; e < S.i0; e++) {
            const int sl = tk * S.i0 + e; const uint8_t* rp = S.W + ((size_t)S.sel[sl] * S.R + rr) * S.rowb; float v;
            if (S.xq) rows_i<1, XW>(S.type, rp, (const char*)S.xq + (size_t)sl * S.xt * (S.xb >> 3), S.xb, S.sx + sl * (S.xt >> 5), S.xt, S.cols, lane, &v); else rows_f<1>(S.type, rp, S.x + (size_t)sl * S.xt, S.xt, S.cols, lane, &v);
            a += S.p0[sl] * v;
        }
    }
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
    if (lane) return;
    if (S.mode == 1) { a = fmaxf(a, 0.f); a *= a; }
    S.y[r] = a;
}
// ---------------------------------------------------------------- vector work
__global__ void k_embed(const uint8_t* W, size_t rowb, const int* ctl, float* x, int E, int B) {   // Q8_0 embedding rows of slots 0..B-1
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= B * E) return;
    const int t = i / E, j = i - t * E; const uint8_t* bp = W + (size_t)ctl[C_TOK + t] * rowb + (size_t)(j >> 5) * 34;
    x[i] = __half2float(*(const __half*)bp) * (float)(int8_t)bp[2 + (j & 31)];
}
// h = x / sqrt(mean(x^2) + eps) * w, one block per group of n values; the weights repeat every wm groups
__global__ void k_rms(const float* x, const float* w, float* h, int n, float eps, int wm) {
    __shared__ float red[1024];
    const float* xg = x + (size_t)blockIdx.x * n; const float* wg = w + (size_t)(blockIdx.x % wm) * n; float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xg[i] * xg[i];
    const float inv = rsqrtf(bsum(red, ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t)blockIdx.x * n + i] = xg[i] * inv * wg[i];
}
// per token: x = x + a (+ b), then the next block's input h = rms(x) * w
__global__ void k_addnorm(float* x, const float* a, const float* b, const float* w, float* h, int n, float eps) {
    __shared__ float red[1024];
    const size_t o = (size_t)blockIdx.x * n; float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = x[o + i] + a[o + i] + (b ? b[o + i] : 0.f); x[o + i] = v; ss += v * v; }
    const float inv = rsqrtf(bsum(red, ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[o + i] = x[o + i] * inv * w[i];
}
// ---- prompt path
// a stored matrix written out in half precision, one warp per row
__global__ void k_deq(int type, const uint8_t* W, size_t rowb, int cols, int rows, __half* out) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return;
    const uint8_t* rp = W + (size_t)r * rowb; __half* o = out + (size_t)r * cols;
    if (type == T_NV4) {
        const int blk = lane >> 3, wd = lane & 7, s = wd >> 1, j0 = (wd & 1) << 2;
        for (int it = 0; it < (cols >> 8); it++) {
            const uint8_t* bp = rp + (size_t)(it * 4 + blk) * 36; const uint32_t sw = *(const uint32_t*)bp, qw = *(const uint32_t*)(bp + 4 + wd * 4);
            const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const int e0 = (it << 8) + (blk << 6) + (s << 4) + j0;
            for (int k = 0; k < 4; k++) { const uint32_t by = (qw >> (8 * k)) & 0xFF; o[e0 + k] = __float2half(sc * e2m1(by & 15)); o[e0 + 8 + k] = __float2half(sc * e2m1(by >> 4)); }
        }
    } else if (type == T_IQ2) {
        const int l = lane & 3;
        for (int b = 0; b < (cols >> 8); b++) {
            const uint8_t* bp = rp + (size_t)b * 66; const uint16_t* qq = (const uint16_t*)(bp + 2 + (lane >> 2) * 8);
            const uint32_t a1 = (uint32_t)qq[2] | ((uint32_t)qq[3] << 16), idx = ((uint32_t)qq[l >> 1] >> (8 * (l & 1))) & 0xFF;
            const uint32_t s7 = (a1 >> (7 * l)) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
            const unsigned long long g = GRID[idx];
            const float db = __half2float(*(const __half*)bp) * (0.5f + (float)(a1 >> 28)) * 0.25f; const int e = (b << 8) + (lane << 3);
            for (int k = 0; k < 8; k++) { const float mag = (float)((g >> (8 * k)) & 0xFF); o[e + k] = __float2half(((sg >> k) & 1) ? -db * mag : db * mag); }
        }
    } else if (type == T_Q80) {
        for (int b = 0; b < (cols >> 5); b++) { const uint8_t* bp = rp + (size_t)b * 34; o[(b << 5) + lane] = __float2half(__half2float(*(const __half*)bp) * (float)(int8_t)bp[2 + lane]); }
    } else if (type == T_BF16) {
        for (int i = lane; i < cols; i += 32) o[i] = __float2half(__uint_as_float((uint32_t)((const uint16_t*)rp)[i] << 16));
    } else {
        for (int i = lane; i < cols; i += 32) o[i] = __float2half(((const float*)rp)[i]);
    }
}
// a token's vector divided by its largest magnitude, in half precision; the magnitude is kept. One block per token
__global__ void k_f2h(const float* x, __half* xh, float* m, int n) {
    __shared__ float red[1024]; const int t = threadIdx.x; const float* xv = x + (size_t)blockIdx.x * n; float mx = 0.f;
    for (int i = t; i < n; i += blockDim.x) mx = fmaxf(mx, fabsf(xv[i]));
    red[t] = mx; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o) red[t] = fmaxf(red[t], red[t + o]); __syncthreads(); }
    const float s = red[0] > 0.f ? red[0] : 1.f; __syncthreads();
    if (t == 0) m[blockIdx.x] = s;
    const float inv = 1.f / s;
    for (int i = t; i < n; i += blockDim.x) xh[(size_t)blockIdx.x * n + i] = __float2half(xv[i] * inv);
}
// multiply result G [T][R] -> out, times the token's input magnitude and the matrix scale; sq: squared ReLU
__global__ void k_pout(const float* G, const float* m, float scale, float* out, int R, int T, int sq, int gh) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)T * R) return;
    float v = (gh ? __half2float(((const __half*)G)[i]) : G[i]) * m[i / R] * scale; if (sq) { v = fmaxf(v, 0.f); v *= v; }
    out[i] = v;
}
__global__ void k_pcache(const float* G, const float* m, float* cache, int R, int T, int pos, int gh) {   // into an attention cache at positions pos ..
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)T * R) return;
    ((__half*)cache)[(size_t)pos * R + i] = __float2half((gh ? __half2float(((const __half*)G)[i]) : G[i]) * m[i / R]);
}
// ssm_in result for a chunk, one thread per (token, row): z, dt, and the convolution's rows of this chunk
__global__ void k_pssm1(const float* G, const float* m, float scale, float* zb, float* dts, float* st, int DI, int CH, int KC, int NHS, int T, int gh) {
    const int R = DI + CH + NHS; const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)T * R) return;
    const int t = (int)(i / R), r = (int)(i - (size_t)t * R); const float v = (gh ? __half2float(((const __half*)G)[i]) : G[i]) * m[t] * scale;
    if (r < DI) zb[(size_t)t * DI + r] = v; else if (r >= DI + CH) dts[t * NHS + (r - DI - CH)] = v; else st[(size_t)(KC - 1 + t) * CH + (r - DI)] = v;
}
// the convolution over the tokens with SiLU, one thread per (token, channel)
__global__ void k_pssm2(const float* st, const float* cw, const float* cb, float* xcs, int CH, int KC, int T) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)T * CH) return;
    const int t = (int)(i / CH), c = (int)(i - (size_t)t * CH); float sum = cb[c];
    for (int k = 0; k < KC; k++) sum += st[(size_t)(t + k) * CH + c] * cw[(size_t)c * KC + k];
    xcs[i] = silu(sum);
}
__global__ void k_copy(const float* s, float* d, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) d[i] = s[i]; }
// the integer inputs of each group member (a token's latent, or zeros for an empty place) side by side
__global__ void k_ggather(const void* xq, const float* sx, void* gq, float* gs, const int* gslot, int NU, int LAT, int xb, int nmem) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)nmem * LAT) return;
    const int mem = (int)(i / LAT), c = (int)(i - (size_t)mem * LAT), sl = gslot[mem], tk = sl < 0 ? 0 : sl / NU;
    if (xb == 8) ((signed char*)gq)[i] = sl < 0 ? 0 : ((const signed char*)xq)[(size_t)tk * LAT + c]; else ((short*)gq)[i] = sl < 0 ? 0 : ((const short*)xq)[(size_t)tk * LAT + c];
    if ((c & 31) == 0) gs[(size_t)mem * (LAT >> 5) + (c >> 5)] = sl < 0 ? 0.f : sx[(size_t)tk * (LAT >> 5) + (c >> 5)];
}
// per token: the weighted sum of its experts' outputs, in slot order
__global__ void k_gsum(const float* gdn, const int* gpos, const float* wts, float* moe, int NU, int LAT, int T) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)T * LAT) return;
    const int tk = (int)(i / LAT), r = (int)(i - (size_t)tk * LAT); float a = 0.f;
    for (int s = 0; s < NU; s++) a += wts[tk * NU + s] * gdn[(size_t)gpos[tk * NU + s] * LAT + r];
    moe[i] = a;
}
// ---- drafter
// the residual stream of the B tokens into the tap buffer [token][tap k][E]
__global__ void k_tap(const float* x, float* tap, int E, int NT, int k, int B) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= B * E) return;
    const int t = i / E; tap[((size_t)t * NT + k) * E + (i - t * E)] = x[i];
}
// rows of n floats per token to their place by position: d[(ctl[C_POS] + t) * n ..]
__global__ void k_put(const float* s, float* d, int n, int B, const int* ctl) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= B * n) return;
    const int t = i / n; d[(size_t)((ctl[C_POS] + t) % GRING) * n + (i - t * n)] = s[i];
}
// drafter keys: per head RMS norm times w, then the rotation for the token's position (pairs i, i + HD/2), stored in
// the cache at that position. One block of HD threads per (token, head).
__global__ void k_dkey(const float* kr, const float* w, float* Kc, const int* ctl, int NKV, int HD, float eps, float base) {
    __shared__ float red[1024]; __shared__ float v[256];
    const int t = blockIdx.x / NKV, hh = blockIdx.x % NKV, i = threadIdx.x, pos = ctl[C_POS] + t;
    const float xv = kr[(size_t)blockIdx.x * HD + i];
    const float inv = rsqrtf(bsum(red, xv * xv) / HD + eps);
    v[i] = xv * inv * w[i]; __syncthreads();
    const int half = HD >> 1, j = i < half ? i : i - half;
    const float th = (float)pos * powf(base, -(float)j / (float)half), c = cosf(th), s = sinf(th);
    ((__half*)Kc)[((size_t)(pos % DRING) * NKV + hh) * HD + i] = __float2half(i < half ? v[i] * c - v[i + half] * s : v[i - half] * s + v[i] * c);
}
// per head RMS norm times w, then the rotation for position ctl[C_POS] + token; rows [token][head][HD], in place
__global__ void k_dqn(float* q, const float* w, const int* ctl, int NHh, int HD, float eps, float base) {
    __shared__ float red[1024]; __shared__ float v[256];
    const int t = blockIdx.x / NHh, i = threadIdx.x, pos = ctl[C_POS] + t;
    const float xv = q[(size_t)blockIdx.x * HD + i];
    const float inv = rsqrtf(bsum(red, xv * xv) / HD + eps);
    v[i] = xv * inv * w[i]; __syncthreads();
    const int half = HD >> 1, j = i < half ? i : i - half;
    const float th = (float)pos * powf(base, -(float)j / (float)half), c = cosf(th), s = sinf(th);
    q[(size_t)blockIdx.x * HD + i] = i < half ? v[i] * c - v[i + half] * s : v[i - half] * s + v[i] * c;
}
// dynamic convolution over the block (kernel 2): out[t] = (dyn[t][side][0][group] + base[side][0]) * x[t]
//   + (dyn[t][side][1][group] + base[side][1]) * x[t - 1], plus add if given. out must not be x.
__global__ void k_dconv(const float* x, const float* dyn, const float* base, const float* add, float* out, int E, int GS, int side, int B) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= B * E) return;
    const int t = i / E, c = i - t * E, NG = E / GS, g = c / GS;
    const float* d = dyn + (size_t)t * 4 * NG + side * 2 * NG; const float* bs = base + (size_t)side * 2 * E;
    float o = (d[g] + bs[c]) * x[i];
    if (t > 0) o += (d[NG + g] + bs[E + c]) * x[i - E];
    out[i] = o + (add ? add[i] : 0.f);
}
// drafter attention, one block of HD threads per (token, head): keys are the cache positions inside the window
// before the block, then the block's own tokens (not causal); the head's sink joins the softmax sum.
__global__ void k_dattn(const float* q, const float* Kc, const float* Vc, const float* kb, const float* vb, const float* sinks, float* out, const int* ctl,
                        int NH, int NKV, int HD, int BS, int win) {
    __shared__ float sc[1152]; __shared__ float red[1024]; __shared__ float qs[256];
    const int t = blockIdx.x / NH, h = blockIdx.x % NH, kv = h / (NH / NKV), i = threadIdx.x, p = ctl[C_POS];
    const int lo = max(0, p + t - (win - 1)), nc = max(0, p - lo), n = nc + BS;
    qs[i] = q[(size_t)blockIdx.x * HD + i]; __syncthreads();
    const float scale = rsqrtf((float)HD); float mx = -1e30f;
    for (int k = i; k < n; k += blockDim.x) {
        float s = 0.f;
        if (k < nc) { const __half* kp = (const __half*)Kc + ((size_t)((lo + k) % DRING) * NKV + kv) * HD; for (int j = 0; j < HD; j++) s += qs[j] * __half2float(kp[j]); }
        else { const float* kp = kb + ((size_t)(k - nc) * NKV + kv) * HD; for (int j = 0; j < HD; j++) s += qs[j] * kp[j]; }
        s *= scale; sc[k] = s; mx = fmaxf(mx, s);
    }
    red[i] = mx; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (i < o) red[i] = fmaxf(red[i], red[i + o]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    float se = 0.f;
    for (int k = i; k < n; k += blockDim.x) { const float e = expf(sc[k] - mx); sc[k] = e; se += e; }
    const float den = bsum(red, se) + expf(sinks[h] - mx);
    float o = 0.f;
    for (int k = 0; k < n; k++) o += sc[k] * (k < nc ? __half2float(((const __half*)Vc)[((size_t)((lo + k) % DRING) * NKV + kv) * HD + i]) : vb[((size_t)(k - nc) * NKV + kv) * HD + i]);
    out[(size_t)blockIdx.x * HD + i] = o / den;
}
__global__ void k_dgate(float* g, const float* u, int n) {              // g = silu(g) * u
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) g[i] = silu(g[i]) * u[i];
}
// ---- corrector
// y[n][r] = act(scale * (W[r] . x[n]) + bias[r]), added to y if add. W is F32 [R][C]. One warp per row and 8 vectors.
__global__ void k_mm(const float* W, const float* x, float* y, const float* bias, float scale, int R, int C, int N, int act, int add) {
    const int id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (id >= ((N + 7) / 8) * R) return;
    const int ng = id / R, r = id - ng * R, n0 = ng * 8, nn = min(8, N - n0); const float* w = W + (size_t)r * C;
    const float* xp[8]; for (int j = 0; j < 8; j++) xp[j] = x + (size_t)(n0 + min(j, nn - 1)) * C;
    float a[8]; for (int j = 0; j < 8; j++) a[j] = 0.f;
    for (int c = lane; c < C; c += 32) { const float wv = w[c]; for (int j = 0; j < 8; j++) a[j] += wv * xp[j][c]; }
    for (int j = 0; j < 8; j++) for (int o = 16; o; o >>= 1) a[j] += __shfl_xor_sync(0xffffffff, a[j], o);
    if (lane) return;
    for (int j = 0; j < nn; j++) { float v = a[j] * scale + (bias ? bias[r] : 0.f); if (act) v = silu(v); float* yp = y + (size_t)(n0 + j) * R + r; *yp = add ? *yp + v : v; }
}
// the K best tokens of logits row s + 1 (ties: lower id first) and their log probabilities; one block per slot s
__global__ void k_dtop(const float* lg, int V, int K, int* cand, float* lp) {
    __shared__ float rv[1024]; __shared__ int ri[1024]; __shared__ float red[1024]; __shared__ float lastv; __shared__ int lasti;
    const int t = threadIdx.x; const float* r = lg + (size_t)(blockIdx.x + 1) * V;
    float m = -INFINITY; for (int i = t; i < V; i += blockDim.x) m = fmaxf(m, r[i]);
    rv[t] = m; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o) rv[t] = fmaxf(rv[t], rv[t + o]); __syncthreads(); }
    const float mx = rv[0]; __syncthreads();
    float se = 0.f; for (int i = t; i < V; i += blockDim.x) se += expf(r[i] - mx);
    const float lse = logf(bsum(red, se));
    if (t == 0) { lastv = INFINITY; lasti = -1; }
    __syncthreads();
    for (int k = 0; k < K; k++) {
        const float lv = lastv; const int li = lasti; float bv = -INFINITY; int bi = 0x7fffffff;
        for (int i = t; i < V; i += blockDim.x) { const float v = r[i]; if ((v < lv || (v == lv && i > li)) && v > bv) { bv = v; bi = i; } }
        rv[t] = bv; ri[t] = bi; __syncthreads();
        for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o && (rv[t + o] > rv[t] || (rv[t + o] == rv[t] && ri[t + o] < ri[t]))) { rv[t] = rv[t + o]; ri[t] = ri[t + o]; } __syncthreads(); }
        if (t == 0) { cand[blockIdx.x * K + k] = ri[0]; lp[blockIdx.x * K + k] = rv[0] - mx - lse; lastv = rv[0]; lasti = ri[0]; }
        __syncthreads();
    }
}
// five features of a candidate, layer norm, then the first feature layer with SiLU; one block of H threads per candidate
__global__ void k_dfeat(const float* lp, const float* nw, const float* nb, const float* W1, const float* b1, float* out, int K, int H) {
    const int n = blockIdx.x, s = n / K, k = n - s * K, r = threadIdx.x; if (r >= H) return;
    float f[5] = { lp[n], expf(lp[n]), lp[n] - lp[s * K], K > 1 ? (float)k / (float)(K - 1) : 0.f, k == 0 ? 1.f : 0.f };
    float mean = 0.f, var = 0.f; for (int j = 0; j < 5; j++) mean += f[j]; mean *= 0.2f;
    for (int j = 0; j < 5; j++) { f[j] -= mean; var += f[j] * f[j]; }
    const float inv = rsqrtf(var * 0.2f + 1e-5f); float a = b1[r];
    for (int j = 0; j < 5; j++) a += W1[r * 5 + j] * (f[j] * inv * nw[j] + nb[j]);
    out[(size_t)n * H + r] = silu(a);
}
__global__ void k_dnode(const float* ts, const float* fs, const float* ps, const float* slot, const float* rank, float* x, int K, int H, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N * H) return;
    const int n = i / H, c = i - n * H, s = n / K, k = n - s * K;
    x[i] = ts[i] + fs[i] + ps[s * H + c] + slot[s * H + c] + rank[k * H + c];
}
// attention among the N candidates; qkv rows are [q | k | v] of H each; bias [head][query][key]. One block of hd threads per (candidate, head)
__global__ void k_lattn(const float* qkv, const float* bias, float* out, int N, int LH, int hd, int H) {
    __shared__ float sc[64]; __shared__ float qs[256];
    const int n = blockIdx.x / LH, h = blockIdx.x % LH, i = threadIdx.x;
    qs[i] = qkv[(size_t)n * 3 * H + h * hd + i]; __syncthreads();
    if (i < N) { const float* kp = qkv + (size_t)i * 3 * H + H + h * hd; float s = 0.f; for (int j = 0; j < hd; j++) s += qs[j] * kp[j]; sc[i] = s * rsqrtf((float)hd) + bias[((size_t)h * N + n) * N + i]; }
    __syncthreads();
    float mx = -1e30f; for (int k = 0; k < N; k++) mx = fmaxf(mx, sc[k]);
    float den = 0.f, o = 0.f;
    for (int k = 0; k < N; k++) { const float e = expf(sc[k] - mx); den += e; o += e * qkv[(size_t)k * 3 * H + 2 * H + h * hd + i]; }
    out[(size_t)n * H + h * hd + i] = o / den;
}
__global__ void k_dfin(const float* x, const float* an, float* fin, int H, int N) {   // [x | anchor | x * anchor]
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N * 3 * H) return;
    const int n = i / (3 * H), c = i - n * 3 * H, part = c / H, j = c - part * H; const float xv = x[(size_t)n * H + j];
    fin[i] = part == 0 ? xv : part == 1 ? an[j] : xv * an[j];
}
__global__ void k_l2(float* v, int n, float eps) {                      // rows to unit length, one block per row
    __shared__ float red[1024]; float ss = 0.f; float* r = v + (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += r[i] * r[i];
    const float inv = 1.f / fmaxf(sqrtf(bsum(red, ss)), eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}
__global__ void k_get(const float* gall, float* ganc, const int* ctl, int E) {      // context feature of the position before the pending token
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < E) ganc[i] = gall[(size_t)(max(ctl[C_POS] - 1, 0) % GRING) * E + i];
}
__global__ void k_dtok(const int* ctl, int* dtok, int mask) { if (threadIdx.x < 8) dtok[threadIdx.x] = threadIdx.x ? mask : ctl[C_TOK]; }
// the walk: slot 0 scores each candidate against the anchor, later slots against the candidate chosen before; the best
// one is taken while its probability among the K is at least pmin. Drafts go to slots 1.. of the control block.
__global__ void k_dwalk(const float* vi, const float* vo, const float* ao, const int* cand, int* ctl, int S, int K, int F, float lsc, float pmin, int nmax) {
    __shared__ float red[1024]; __shared__ int pred; __shared__ int stop;
    const int i = threadIdx.x;
    if (i == 0) { pred = 0; stop = 0; ctl[C_ND] = 0; }
    __syncthreads();
    for (int s = 0; s < S && s < nmax; s++) {
        const float ref = s == 0 ? ao[i] : vo[((size_t)(s - 1) * K + pred) * F + i];
        float sc[8];
        for (int k = 0; k < K; k++) sc[k] = lsc * bsum(red, vi[((size_t)s * K + k) * F + i] * ref);
        if (i == 0) {
            int b = 0; for (int k = 1; k < K; k++) if (sc[k] > sc[b]) b = k;
            float sum = 0.f; for (int k = 0; k < K; k++) sum += expf(sc[k] - sc[b]);
            if (pmin > 0.f && 1.f / sum < pmin) stop = 1; else { ctl[C_TOK + 1 + s] = cand[s * K + b]; ctl[C_ND] = s + 1; pred = b; }
        }
        __syncthreads();
        if (stop) break;
    }
}
// x -> integers of xb bits with one scale per 32 values (value = integer * scale). One warp per 32 values.
__global__ void k_qx(const float* x, void* xq, float* sx, int xb) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const float v = x[i], top = xb == 8 ? 127.f : 32767.f; float m = fabsf(v);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const int q = __float2int_rn(m > 0.f ? v * (top / m) : 0.f);
    if (xb == 8) ((signed char*)xq)[i] = (signed char)q; else ((short*)xq)[i] = (short)q;
    if ((threadIdx.x & 31) == 0) sx[i >> 5] = m / top;
}
// state space: the recurrent state over the B tokens of the pass, one block per head, one warp per dimension at a
// time, each lane holding DS/32 state values. write = 0: outputs y for every token, the stored state is left alone.
// write = 1: no outputs; the state is brought forward by ctl[C_NCOMMIT] tokens and stored.
__global__ void k_scan(const float* z, const float* dts, const float* xc, float* state, const float* dtb, const float* A, const float* D, float* y,
                       int DI, int CH, int NHS, int DS, int NG, int B, int write, const int* ctl) {
    // grid: NHS * parts blocks, and every warp has one state dimension d of its head (parts * warps per block >= dimensions per head).
    // Per token the block loads that token's B and C vectors once into shared memory. DS <= 256, block of at least 2 * DS threads.
    __shared__ float sB[256], sC[256], sdt[1024], sdA[1024];
    const int parts = gridDim.x / NHS, h = blockIdx.x / parts, part = blockIdx.x - h * parts, hd = DI / NHS, g = h / (NHS / NG), wp = threadIdx.x >> 5, lane = threadIdx.x & 31,
              NW = blockDim.x >> 5, nper = DS >> 5, tx = threadIdx.x;
    const int nt = write == 1 ? min(B, ctl[C_NCOMMIT]) : B;
    if (nt <= 0) return;
    const int d = part * NW + wp; const bool live = d < hd; const int b0 = h * hd + (live ? d : 0);
    float* sp = state + (size_t)b0 * DS; float s[8];
    for (int k = 0; k < nper; k++) s[k] = live ? sp[lane + 32 * k] : 0.f;
    for (int t = tx; t < nt && t < 1024; t += blockDim.x) { const float dv = dts[t * NHS + h] + dtb[h], dt = dv > 20.f ? dv : log1pf(expf(dv)); sdt[t] = dt; sdA[t] = expf(dt * A[h]); }   // once per token and head
    __syncthreads();
    for (int t = 0; t < nt; t++) {
        const float* xt = xc + (size_t)t * CH; const float* Bp = xt + DI + g * DS;
        if (tx < DS) sB[tx] = Bp[tx]; else if (tx < 2 * DS) sC[tx - DS] = Bp[NG * DS + tx - DS];
        __syncthreads();
        if (live) {
            const float dt = sdt[t], dA = sdA[t];
            const float xv = xt[b0], xdt = xv * dt; float acc = 0.f;
            for (int k = 0; k < nper; k++) { const int c = lane + 32 * k; s[k] = s[k] * dA + xdt * sB[c]; acc += s[k] * sC[c]; }
            if (write != 1) {
                for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
                if (lane == 0) y[(size_t)t * DI + b0] = silu(z[(size_t)t * DI + b0]) * (acc + xv * D[h]);
            }
        }
        __syncthreads();
    }
    if (write && live) for (int k = 0; k < nper; k++) sp[lane + 32 * k] = s[k];
}
// the convolution state after ctl[C_NCOMMIT] tokens of the pass: rows n .. n+KC-2 become rows 0 .. KC-2
__global__ void k_cconv(float* st, int CH, int KC, const int* ctl) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, n = ctl[C_NCOMMIT]; if (c >= CH || n <= 0) return;
    float tmp[8];
    for (int i = 0; i < KC - 1; i++) tmp[i] = st[(size_t)(n + i) * CH + c];
    for (int i = 0; i < KC - 1; i++) st[(size_t)i * CH + c] = tmp[i];
}
// attention: one block per (token, query head) over the cache up to the token's own position
__global__ void k_attn(const float* q, const float* Kc_, const float* Vc_, float* sc, float* out, const int* ctl, int cap, int NH, int NKV, int HD) {
    // blocks of HD * SEG threads: thread = (part, dimension). Scores: each thread takes every blockDim-th position.
    // Values: part j sums the positions j, j + SEG, ..; the parts are added at the end.
    __shared__ float red[1024]; __shared__ float part[1024];
    const int tk = blockIdx.x / NH, h = blockIdx.x - tk * NH, g = h / (NH / NKV), t = threadIdx.x, d = t % HD, seg = t / HD, SEG = blockDim.x / HD, npos = ctl[C_POS] + tk + 1; const float kq = rsqrtf((float)HD);
    const __half* Kc = (const __half*)Kc_; const __half* Vc = (const __half*)Vc_;
    const float* qh = q + (size_t)blockIdx.x * HD; float* sh = sc + (size_t)blockIdx.x * cap;
    float mx = -INFINITY;
    for (int p = t; p < npos; p += blockDim.x) {
        float s = 0.f; const __half* kp = Kc + ((size_t)p * NKV + g) * HD;
        for (int e = 0; e < HD; e++) s += qh[e] * __half2float(kp[e]);
        s *= kq; sh[p] = s; mx = fmaxf(mx, s);
    }
    red[t] = mx; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o) red[t] = fmaxf(red[t], red[t + o]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    float sum = 0.f;
    for (int p = t; p < npos; p += blockDim.x) { const float w = expf(sh[p] - mx); sh[p] = w; sum += w; }
    sum = bsum(red, sum);
    float acc = 0.f;
    for (int p = seg; p < npos; p += SEG) acc += sh[p] * __half2float(Vc[((size_t)p * NKV + g) * HD + d]);
    part[t] = acc; __syncthreads();
    if (seg == 0) { float a = 0.f; for (int s = 0; s < SEG; s++) a += part[s * HD + d]; out[(size_t)blockIdx.x * HD + d] = a / sum; }
}
// ---- attention in parallel over the positions (head size 128, up to 16 heads per cache head)
static const int APPB = 256;                                           // positions per block
// scores: grid (tokens * cache heads, position blocks). One warp per position; a lane holds 4 dimensions of the cache row
__global__ void k_att1(const float* q, const float* Kc_, float* sc, const int* ctl, int cap, int NH, int NKV, int HD) {
    const int tk = blockIdx.x / NKV, g = blockIdx.x - tk * NKV, HG = NH / NKV, wp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int npos = ctl[C_POS] + tk + 1, p0 = blockIdx.y * APPB, p1 = min(p0 + APPB, npos); if (p0 >= npos) return;
    const float kq = rsqrtf((float)HD); const int h0 = tk * NH + g * HG; const __half* Kc = (const __half*)Kc_;
    float qv[16][4];
    for (int h = 0; h < 16; h++) for (int j = 0; j < 4; j++) qv[h][j] = h < HG ? q[(size_t)(h0 + h) * HD + lane * 4 + j] * kq : 0.f;
    for (int p = p0 + wp; p < p1; p += NW) {
        const unsigned long long kb = *(const unsigned long long*)(Kc + ((size_t)p * NKV + g) * HD + lane * 4);
        const float k0 = __half2float(__ushort_as_half((unsigned short)kb)), k1 = __half2float(__ushort_as_half((unsigned short)(kb >> 16))),
                    k2 = __half2float(__ushort_as_half((unsigned short)(kb >> 32))), k3 = __half2float(__ushort_as_half((unsigned short)(kb >> 48)));
        float s[16];
        for (int h = 0; h < 16; h++) s[h] = qv[h][0] * k0 + qv[h][1] * k1 + qv[h][2] * k2 + qv[h][3] * k3;
        for (int h = 0; h < 16; h++) for (int o = 16; o; o >>= 1) s[h] += __shfl_xor_sync(0xffffffff, s[h], o);
        float mine = 0.f; for (int h = 0; h < 16; h++) if (lane == h) mine = s[h];
        if (lane < HG) sc[(size_t)(h0 + lane) * cap + p] = mine;
    }
}
// softmax weights in place and 1 / their sum; one block per (token, head)
__global__ void k_att2(float* sc, float* inv, const int* ctl, int cap, int NH) {
    __shared__ float red[1024]; const int tk = blockIdx.x / NH, t = threadIdx.x, npos = ctl[C_POS] + tk + 1; float* sh = sc + (size_t)blockIdx.x * cap;
    float mx = -INFINITY; for (int p = t; p < npos; p += blockDim.x) mx = fmaxf(mx, sh[p]);
    red[t] = mx; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o) red[t] = fmaxf(red[t], red[t + o]); __syncthreads(); }
    mx = red[0]; __syncthreads();
    float sum = 0.f; for (int p = t; p < npos; p += blockDim.x) { const float w = expf(sh[p] - mx); sh[p] = w; sum += w; }
    sum = bsum(red, sum); if (t == 0) inv[blockIdx.x] = 1.f / sum;
}
// weighted values of one block of positions for the 16 heads: pout[(token * cache heads) * NPB + block][head][dimension]
__global__ void k_att3(const float* Vc_, const float* sc, float* pout, const int* ctl, int cap, int NH, int NKV, int HD, int NPB) {
    __shared__ float tot[2048];
    const int tk = blockIdx.x / NKV, g = blockIdx.x - tk * NKV, HG = NH / NKV, wp = threadIdx.x >> 5, lane = threadIdx.x & 31, NW = blockDim.x >> 5;
    const int npos = ctl[C_POS] + tk + 1, p0 = blockIdx.y * APPB, p1 = min(p0 + APPB, npos); if (p0 >= npos) return;
    const int h0 = tk * NH + g * HG; const __half* Vc = (const __half*)Vc_;
    float acc[16][4]; for (int h = 0; h < 16; h++) for (int j = 0; j < 4; j++) acc[h][j] = 0.f;
    for (int p = p0 + wp; p < p1; p += NW) {
        const unsigned long long vb = *(const unsigned long long*)(Vc + ((size_t)p * NKV + g) * HD + lane * 4);
        const float v0 = __half2float(__ushort_as_half((unsigned short)vb)), v1 = __half2float(__ushort_as_half((unsigned short)(vb >> 16))),
                    v2 = __half2float(__ushort_as_half((unsigned short)(vb >> 32))), v3 = __half2float(__ushort_as_half((unsigned short)(vb >> 48)));
        const float wl = lane < HG ? sc[(size_t)(h0 + lane) * cap + p] : 0.f;
        for (int h = 0; h < 16; h++) { const float wh = __shfl_sync(0xffffffff, wl, h); acc[h][0] += wh * v0; acc[h][1] += wh * v1; acc[h][2] += wh * v2; acc[h][3] += wh * v3; }
    }
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) tot[i] = 0.f;
    __syncthreads();
    for (int w = 0; w < NW; w++) { if (wp == w) for (int h = 0; h < 16; h++) for (int j = 0; j < 4; j++) tot[h * 128 + lane * 4 + j] += acc[h][j]; __syncthreads(); }   // warps in a fixed order
    float* po = pout + ((size_t)blockIdx.x * NPB + blockIdx.y) * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) po[i] = tot[i];
}
// the parts added up in order and divided by the sum of the weights; one block of HD threads per (token, head)
__global__ void k_att4(const float* pout, const float* inv, float* out, const int* ctl, int NH, int NKV, int HD, int NPB) {
    const int tk = blockIdx.x / NH, h = blockIdx.x - tk * NH, HG = NH / NKV, g = h / HG, hh = h - g * HG, d = threadIdx.x, npos = ctl[C_POS] + tk + 1, nb = (npos + APPB - 1) / APPB;
    const float* po = pout + (size_t)(tk * NKV + g) * NPB * 2048 + hh * 128 + d; float a = 0.f;
    for (int pb = 0; pb < nb; pb++) a += po[(size_t)pb * 2048];
    out[(size_t)blockIdx.x * HD + d] = a * inv[blockIdx.x];
}
// router, one block per token: sigmoid, the NU best by (probability + bias) in order, weights = probability / their sum * scale
__global__ void k_router(const float* lg, const float* bias, int* sel, float* wts, int N, int NU, float wscale) {
    __shared__ float pr[512], scv[512], wsel[16];
    const int i = threadIdx.x; const float* l = lg + (size_t)blockIdx.x * N;
    if (i < N) { pr[i] = 1.f / (1.f + expf(-l[i])); scv[i] = pr[i] + bias[i]; }
    __syncthreads();
    if (i < N) {
        int rank = 0;
        for (int j = 0; j < N; j++) rank += (scv[j] > scv[i]) || (scv[j] == scv[i] && j < i);
        if (rank < NU) { sel[blockIdx.x * NU + rank] = i; wsel[rank] = pr[i]; }
    }
    __syncthreads();
    if (i == 0) { float sum = 0.f; for (int k = 0; k < NU; k++) sum += wsel[k]; sum = fmaxf(sum, 6.103515625e-5f); for (int k = 0; k < NU; k++) wts[blockIdx.x * NU + k] = wsel[k] / sum * wscale; }
}
// greedy pick per token (blockIdx.y): the largest logit, lowest index on a tie, in two stages
__global__ void k_amax1(const float* lg, int V, float* pv, int* pi, int nb) {
    __shared__ float rv[1024]; __shared__ int ri[1024];
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = threadIdx.x; const float* l = lg + (size_t)blockIdx.y * V;
    rv[t] = i < V ? l[i] : -INFINITY; ri[t] = i; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o && (rv[t + o] > rv[t] || (rv[t + o] == rv[t] && ri[t + o] < ri[t]))) { rv[t] = rv[t + o]; ri[t] = ri[t + o]; } __syncthreads(); }
    if (t == 0) { pv[blockIdx.y * nb + blockIdx.x] = rv[0]; pi[blockIdx.y * nb + blockIdx.x] = ri[0]; }
}
__global__ void k_amax2(const float* pv, const int* pi, int nb, int* ctl) {
    __shared__ float rv[1024]; __shared__ int ri[1024];
    const int t = threadIdx.x; const float* v = pv + blockIdx.x * nb; const int* ix = pi + blockIdx.x * nb;
    rv[t] = t < nb ? v[t] : -INFINITY; ri[t] = t < nb ? ix[t] : 0x7fffffff; __syncthreads();
    for (int o = blockDim.x >> 1; o; o >>= 1) { if (t < o && (rv[t + o] > rv[t] || (rv[t + o] == rv[t] && ri[t + o] < ri[t]))) { rv[t] = rv[t + o]; ri[t] = ri[t + o]; } __syncthreads(); }
    if (t == 0) ctl[C_OUT + blockIdx.x] = ri[0];
}
// keep the drafts the model agrees with. Slots 1..ND hold drafts; out[j] is the model's pick after slot j. Every kept
// draft makes the next pick valid. Emits the picks, moves the position, puts the last pick in slot 0.
__global__ void k_accept(int* ctl, int* outtok, int ND, int cap) {
    int n = 0;
    const int ns = ctl[C_NSTOP];
    while (n < ND && ctl[C_OUT + n] == ctl[C_TOK + 1 + n]) { bool st = false; for (int q = 0; q < ns; q++) st |= ctl[C_OUT + n] == ctl[C_STOP + q]; if (st) break; n++; }
    const int cnt = ctl[C_CNT];
    for (int j = 0; j <= n; j++) if (cnt + j < cap) outtok[cnt + j] = ctl[C_OUT + j];
    ctl[C_CNT] = cnt + n + 1; ctl[C_TOK] = ctl[C_OUT + n]; ctl[C_POS] += n + 1; ctl[C_ACC] = n; ctl[C_NCOMMIT] = n + 1; ctl[C_CYC] += 1; ctl[C_ACCSUM] += n;
}

// ---------------------------------------------------------------- host side
static const Ten& tn(const std::string& n) {
    auto it = TT.find(n);
    if (it == TT.end() || !it->second.d) { printf("tensor %s is missing\n", n.c_str()); DIE(); }
    return it->second;
}
static double kvl(const std::string& k, int il) {                     // a per block value, or the single value for all blocks
    auto it = KV.find(k + "." + std::to_string(il));
    if (it != KV.end()) return it->second;
    it = KV.find(k); return it == KV.end() ? 0.0 : it->second;
}
static size_t g_vram = 0;
static float ue_host(uint32_t x) { const uint32_t e = (x >> 3) & 15, m = x & 7; if (x == 0 || x == 0x7F) return 0.f; if (e == 0) return (float)m * (1.f / 1024.f); const uint32_t b = ((e + 119) << 23) | (m << 20); float f; memcpy(&f, &b, 4); return f; }
static float h2f_host(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023; uint32_t b;
    if (e == 0) { if (m == 0) b = s << 31; else { int sh = 0; uint32_t mm = m; while (!(mm & 1024)) { mm <<= 1; sh++; } b = (s << 31) | ((uint32_t)(113 - sh) << 23) | ((mm & 1023) << 13); } }
    else if (e == 31) b = (s << 31) | 0x7F800000u | (m << 13);
    else b = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}
static uint16_t f2h_up(float f) {                                      // a positive float to half precision, rounded up
    if (!(f > 0.f)) return 0;
    uint32_t b; memcpy(&b, &f, 4); int e = (int)((b >> 23) & 255) - 127; uint32_t m = b & 0x7FFFFF;
    if (e < -14) return 0x0400; if (e > 15) return 0x7BFF;
    uint32_t mt = m >> 13; if (m & 0x1FFF) mt++;
    if (mt == 1024) { mt = 0; e++; if (e > 15) return 0x7BFF; }
    return (uint16_t)(((e + 15) << 10) | mt);
}
static float e2_host(uint32_t n) { static const float mg[8] = {0, 1, 2, 3, 4, 6, 8, 12}; return (n & 8) ? -mg[n & 7] : mg[n & 7]; }
static int g_prof = 0; static std::vector<std::pair<std::string, double>> g_pt; static hrc::time_point g_pl;
static void PF(const char* l) {
    if (!g_prof) return;
    CK(cudaDeviceSynchronize()); const auto n = hrc::now(); const double d = std::chrono::duration<double>(n - g_pl).count(); g_pl = n;
    for (auto& kv : g_pt) if (kv.first == l) { kv.second += d; return; }
    g_pt.push_back({l, d});
}
// a matrix times the token vectors x[t] = x + t * xt, results at y + t * yt
static Seg dense(const Ten& W, const float* x, int xt, float* y, int yt, float scale = 1.f, int post = 0) {
    Seg s; memset(&s, 0, sizeof s);
    s.W = W.d; s.x = x; s.xt = xt; s.y = y; s.yt = yt; s.rowb = W.rowb(); s.type = W.type; s.R = W.rows; s.cols = W.cols; s.nrows = W.rows; s.post = post; s.scale = scale;
    return s;
}
static int g_xb = 16;                                                 // width of the integer inputs
static void job(int B, std::initializer_list<Seg> L) {
    Job J; J.n = 0; int total = 0;
    for (const Seg& s : L) { J.s[J.n++] = s; total += s.nrows; }
    const int grid = (total + 7) / 8;
    switch (B) {
        case 1: if (g_xb == 8) k_job<1, 8><<<grid, 256, 0, g_st>>>(J); else k_job<1, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 2: if (g_xb == 8) k_job<2, 8><<<grid, 256, 0, g_st>>>(J); else k_job<2, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 3: if (g_xb == 8) k_job<3, 8><<<grid, 256, 0, g_st>>>(J); else k_job<3, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 4: if (g_xb == 8) k_job<4, 8><<<grid, 256, 0, g_st>>>(J); else k_job<4, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 5: if (g_xb == 8) k_job<5, 8><<<grid, 256, 0, g_st>>>(J); else k_job<5, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 6: if (g_xb == 8) k_job<6, 8><<<grid, 256, 0, g_st>>>(J); else k_job<6, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 7: if (g_xb == 8) k_job<7, 8><<<grid, 256, 0, g_st>>>(J); else k_job<7, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 16: if (g_xb == 8) k_job<16, 8><<<grid, 256, 0, g_st>>>(J); else k_job<16, 16><<<grid, 256, 0, g_st>>>(J); break;
        case 32: if (g_xb == 8) k_job<32, 8><<<grid, 256, 0, g_st>>>(J); else k_job<32, 16><<<grid, 256, 0, g_st>>>(J); break;
        default: if (g_xb == 8) k_job<8, 8><<<grid, 256, 0, g_st>>>(J); else k_job<8, 16><<<grid, 256, 0, g_st>>>(J); break;
    }
}

// ---------------------------------------------------------------- library side
#ifdef _WIN32
#define SPW_API extern "C" __declspec(dllexport)
#else
#define SPW_API extern "C" __attribute__((visibility("default")))
#endif
enum { OP_RESET = 1, OP_FEED, OP_LOGITS, OP_GEN, OP_CKPT, OP_RESTORE, OP_SPEC, OP_STATS, OP_CLOSE };
struct Cmd { int op = 0, a = 0, n = 0, want = 0, rc = 0; const int* ids = nullptr; float* fout = nullptr; long long* lout = nullptr;
             int n_max = 0, top_k = 0, n_stop = 0; float temp = 0.f, top_p = 1.f, min_p = 0.f; unsigned long long seed = 0; const int* stop = nullptr; int* out = nullptr;
             int (*cb)(int, void*) = nullptr; void* user = nullptr; };
struct Server { std::thread th; std::mutex m; std::condition_variable cv; Cmd* cur = nullptr; bool busy = false, ready = false, failed = false;
                std::string info; std::vector<std::string> args; int pos = 0, ctx = 0, n_vocab = 0, has_dft = 0; };
static std::string g_err;
static int call(Server* s, Cmd& c) { std::unique_lock<std::mutex> lk(s->m); s->cur = &c; s->busy = true; s->cv.notify_all(); s->cv.wait(lk, [&] { return !s->busy; }); return c.rc; }

static int engine_main(int argc, char** argv, Server* srv) {
    TT.clear(); KV.clear(); g_vram = 0; g_st = 0; g_ar = Arena();
    if (argc < 2) { printf("usage: nemo_engine MANIFEST --ids 1,2,3 [--gen N] [--oracle 0,1,3,7] [--chunk 8] [--dump FILE] [--device 1] [--ctx 4096] [--wscale 5]\n"); return 1; }
    std::vector<int> tapl; const char* taps = nullptr; const char *dftm = nullptr, *dftdump = nullptr, *dhdump = nullptr; std::vector<int> dtest; int DMASK = 990, DMAX = 7, realrun = 0; float PMIN = 0.5f;
    std::vector<int> ids, oracle; int gen = 0, device = 1, CTX = 4096, chunk = MAXB; const char* dump = nullptr; float wscale = 5.f;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--ids" && i + 1 < argc) { for (char* p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) ids.push_back(atoi(p)); }
        else if (a == "--oracle" && i + 1 < argc) { for (char* p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) oracle.push_back(std::max(0, std::min(MAXB - 1, atoi(p)))); }
        else if (a == "--gen" && i + 1 < argc) gen = atoi(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk = std::max(1, std::min(MAXB, atoi(argv[++i])));
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--taps" && i + 1 < argc) taps = argv[++i];
        else if (a == "--dft" && i + 1 < argc) dftm = argv[++i];
        else if (a == "--dftdump" && i + 1 < argc) dftdump = argv[++i];
        else if (a == "--dhdump" && i + 1 < argc) dhdump = argv[++i];
        else if (a == "--dmask" && i + 1 < argc) DMASK = atoi(argv[++i]);
        else if (a == "--dmax" && i + 1 < argc) DMAX = std::max(0, std::min(MAXB - 1, atoi(argv[++i])));
        else if (a == "--pmin" && i + 1 < argc) PMIN = (float)atof(argv[++i]);
        else if (a == "--real" && i + 1 < argc) realrun = atoi(argv[++i]);
        else if (a == "--dfttest" && i + 1 < argc) { for (char* q = strtok(argv[++i], ","); q; q = strtok(nullptr, ",")) dtest.push_back(atoi(q)); }
        else if (a == "--tapl" && i + 1 < argc) { for (char* q = strtok(argv[++i], ","); q; q = strtok(nullptr, ",")) tapl.push_back(atoi(q)); }
        else if (a == "--device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) CTX = atoi(argv[++i]);
        else if (a == "--wscale" && i + 1 < argc) wscale = (float)atof(argv[++i]);
    }
    if (ids.empty() && !srv) { printf("no token ids given\n"); return 1; }
    const auto t0 = hrc::now();
    if (device < 0) {                                                 // newest card, then the one with most memory (no context is made on the others)
        int nd_ = 0, best = 0; long long bk = -1; cudaGetDeviceCount(&nd_);
        for (int i = 0; i < nd_; i++) { cudaDeviceProp pr; if (cudaGetDeviceProperties(&pr, i) != cudaSuccess) continue; const long long k = ((long long)pr.major * 100 + pr.minor) * (1ll << 40) + (long long)(pr.totalGlobalMem >> 20); if (k > bk) { bk = k; best = i; } }
        device = best;
    }
    CK(cudaSetDevice(device));
    { size_t f0 = 0, t0_ = 0; CK(cudaMemGetInfo(&f0, &t0_)); printf("at the start: %lld MiB free on the card of %lld\n", (long long)(f0 >> 20), (long long)(t0_ >> 20)); }
    // manifest: M path / K key value / T name type rows cols experts offset nbytes
    std::string model; std::vector<std::string> order;
    { FILE* f = fopen(argv[1], "r"); if (!f) { printf("cannot open %s\n", argv[1]); return 1; }
      char line[2048];
      while (fgets(line, sizeof line, f)) {
          size_t n = strlen(line); while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
          if (line[0] == 'M') model = line + 2;
          else if (line[0] == 'K') { char k[512]; double v; if (sscanf(line + 2, "%511s %lf", k, &v) == 2) KV[k] = v; }
          else if (line[0] == 'T') { char nm[512]; Ten t; unsigned long long off, nb; if (sscanf(line + 2, "%511s %d %d %d %d %llu %llu", nm, &t.type, &t.rows, &t.cols, &t.ne, &off, &nb) == 7) { t.off = off; t.nbytes = nb; TT[nm] = t; order.push_back(nm); } }
      }
      fclose(f); }
    { FILE* f = fopen(model.c_str(), "rb"); if (!f) { printf("cannot open %s\n", model.c_str()); return 1; }
      const size_t CH = (size_t)64 << 20; std::vector<uint8_t> buf(CH);
      size_t wtot = 0, woff = 0; for (auto& nm : order) wtot += (TT[nm].nbytes + 64 + 255) & ~(size_t)255;
      uint8_t* wbase = nullptr; if (cudaMalloc(&wbase, wtot) != cudaSuccess) { wbase = nullptr; cudaGetLastError(); }
      for (auto& nm : order) {
          Ten& t = TT[nm];
          if ((t.type == T_IQ2 || t.type == T_NV4) && t.cols % 256) { printf("tensor %s: row length %d is not a multiple of 256\n", nm.c_str(), t.cols); return 1; }
          if (t.type != T_F32 && t.type != T_Q80 && t.type != T_IQ2 && t.type != T_NV4) { printf("tensor %s has type %d, which this engine does not read\n", nm.c_str(), t.type); return 1; }
          if (wbase) { t.d = wbase + woff; woff += (t.nbytes + 64 + 255) & ~(size_t)255; } else CK(cudaMalloc(&t.d, t.nbytes + 64));
          g_vram += t.nbytes;
          _fseeki64(f, (long long)t.off, SEEK_SET);
          for (size_t done = 0; done < t.nbytes;) { const size_t n = std::min(CH, t.nbytes - done); if (fread(buf.data(), 1, n, f) != n) { printf("short read in %s\n", nm.c_str()); return 1; } CK(cudaMemcpy(t.d + done, buf.data(), n, cudaMemcpyHostToDevice)); done += n; }
      }
      fclose(f); }
    if (dftm) {                                                       // the drafter: tensors and keys get the prefix "d."
        FILE* f = fopen(dftm, "r"); if (!f) { printf("cannot open %s\n", dftm); return 1; }
        std::string dpath; std::vector<std::string> dord; char line[2048]; size_t dbytes = 0;
        while (fgets(line, sizeof line, f)) {
            size_t n = strlen(line); while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
            if (line[0] == 'M') dpath = line + 2;
            else if (line[0] == 'K') { char k[512]; double v; if (sscanf(line + 2, "%511s %lf", k, &v) == 2) KV[std::string("d.") + k] = v; }
            else if (line[0] == 'T') { char nm[512]; Ten tt; unsigned long long off, nb; if (sscanf(line + 2, "%511s %d %d %d %d %llu %llu", nm, &tt.type, &tt.rows, &tt.cols, &tt.ne, &off, &nb) == 7) { tt.off = off; tt.nbytes = nb; TT[std::string("d.") + nm] = tt; dord.push_back(std::string("d.") + nm); } }
        }
        fclose(f);
        f = fopen(dpath.c_str(), "rb"); if (!f) { printf("cannot open %s\n", dpath.c_str()); return 1; }
        std::vector<uint8_t> buf;
        for (auto& nm : dord) {
            Ten& tt = TT[nm];
            if (tt.type != T_F32 && tt.type != T_BF16 && tt.type != T_NV4) { printf("drafter tensor %s has type %d, which this engine does not read\n", nm.c_str(), tt.type); return 1; }
            buf.resize(tt.nbytes); dbytes += tt.nbytes;
            _fseeki64(f, (long long)tt.off, SEEK_SET);
            if (fread(buf.data(), 1, tt.nbytes, f) != tt.nbytes) { printf("short read in %s\n", nm.c_str()); return 1; }
            bool corr = nm.find("lilicorr.") != std::string::npos;
            if (nm.compare(0, 6, "d.blk.") == 0) corr = atoi(nm.c_str() + 6) >= (int)KV["d.block_count"];
            if (corr && tt.type == T_NV4) {                               // the corrector's small matrices are kept as floats
                std::vector<float> fw((size_t)tt.rows * tt.cols); const size_t rb = tt.rowb();
                for (int r = 0; r < tt.rows; r++) for (int bl = 0; bl < tt.cols / 64; bl++) {
                    const uint8_t* bp = buf.data() + (size_t)r * rb + (size_t)bl * 36; float* o = fw.data() + (size_t)r * tt.cols + bl * 64;
                    for (int s = 0; s < 4; s++) { const float sc = ue_host(bp[s]); for (int j = 0; j < 8; j++) { const uint8_t by = bp[4 + s * 8 + j]; o[s * 16 + j] = sc * e2_host(by & 15); o[s * 16 + j + 8] = sc * e2_host(by >> 4); } }
                }
                tt.type = T_F32; tt.nbytes = fw.size() * 4; tt.d = g_ar.get(tt.nbytes + 64);
                CK(cudaMemcpy(tt.d, fw.data(), tt.nbytes, cudaMemcpyHostToDevice));
            } else if (tt.type == T_BF16 && tt.cols % 256 == 0 && (size_t)tt.rows * tt.cols >= ((size_t)1 << 20)) {   // large BF16 matrices become Q8_0
                const size_t nb = (size_t)tt.cols / 32; std::vector<uint8_t> q8((size_t)tt.rows * nb * 34); const uint16_t* src = (const uint16_t*)buf.data();
                for (size_t r = 0; r < (size_t)tt.rows; r++) for (size_t bl = 0; bl < nb; bl++) {
                    float v[32], mx = 0.f; for (int j = 0; j < 32; j++) { const uint32_t u = (uint32_t)src[r * tt.cols + bl * 32 + j] << 16; memcpy(&v[j], &u, 4); mx = std::max(mx, fabsf(v[j])); }
                    const uint16_t dh = f2h_up(mx / 127.f); const float d = h2f_host(dh), inv = d > 0.f ? 1.f / d : 0.f; uint8_t* o = q8.data() + (r * nb + bl) * 34;
                    memcpy(o, &dh, 2); for (int j = 0; j < 32; j++) o[2 + j] = (uint8_t)(int8_t)std::max(-127L, std::min(127L, lrintf(v[j] * inv)));
                }
                tt.type = T_Q80; tt.nbytes = q8.size(); tt.d = g_ar.get(tt.nbytes + 64);
                CK(cudaMemcpy(tt.d, q8.data(), tt.nbytes, cudaMemcpyHostToDevice));
            } else { tt.d = g_ar.get(tt.nbytes + 64); CK(cudaMemcpy(tt.d, buf.data(), tt.nbytes, cudaMemcpyHostToDevice)); }
        }
        fclose(f); printf("drafter: %zu tensors, %.2f GiB on the GPU\n", dord.size(), dbytes / 1073741824.0);
    }
    {                                                                 // the context is sized to the memory that is left: about 30 KB per position (attention and drafter caches)
        size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot));
        const long long room = (long long)fr - (850ll << 20);       // measured: 580 MiB of fixed buffers, the rest is margin for cuBLAS and the graphs
        const int fit = (int)std::max(2048ll, std::min(131072ll, room / 10100 / 1024 * 1024));
        printf("after the weights: %lld MiB free on the card of %lld; a context of up to %d positions fits\n", (long long)(fr >> 20), (long long)(tot >> 20), fit);
        if (srv) CTX = CTX <= 0 ? fit : std::min(CTX, fit);
        else if (CTX <= 0) CTX = fit;
    }
    const int NL = (int)KV["block_count"], E = (int)KV["embedding_length"], NH = (int)KV["attention.head_count"], HD = (int)KV["attention.key_length"], AD = NH * HD;
    const float EPS = (float)KV["attention.layer_norm_rms_epsilon"];
    const Ten &emb = tn("token_embd.weight"), &outw = tn("output.weight");
    const int V = outw.rows, NBV = (V + 1023) / 1024;
    // 0 state space, 1 attention, 2 feed forward
    std::vector<int> kind(NL); int n_s = 0, n_a = 0, n_f = 0, FEmax = 0, NEmax = 0, NUmax = 0, SUmax = 0;
    for (int il = 0; il < NL; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int ff = (int)kvl("feed_forward_length", il), nkv = (int)kvl("attention.head_count_kv", il);
        kind[il] = (nkv == 0 && ff == 0) ? 0 : ff == 0 ? 1 : 2;
        (kind[il] == 0 ? n_s : kind[il] == 1 ? n_a : n_f)++;
        if (kind[il] == 2) { const Ten& up = tn(p + "ffn_up_exps.weight"); FEmax = std::max(FEmax, up.rows); NEmax = std::max(NEmax, up.ne); NUmax = std::max(NUmax, (int)kvl("expert_used_count", il)); SUmax = std::max(SUmax, tn(p + "ffn_up_shexp.weight").rows); }
    }
    if (NEmax > 512 || NUmax > 16 || NBV > 1024 || E % 256 || E > 8192) { printf("sizes outside what the kernels handle\n"); return 1; }
    int first_s = 0; while (kind[first_s] != 0) first_s++;
    const std::string ps = "blk." + std::to_string(first_s) + ".";
    const int DI = tn(ps + "ssm_out.weight").cols, CHN = tn(ps + "ssm_conv1d.weight").rows, KC = tn(ps + "ssm_conv1d.weight").cols, NHS = tn(ps + "ssm_a").rows,
              NG = tn(ps + "ssm_norm.weight").rows, DS = (CHN - DI) / 2 / NG, ZX = tn(ps + "ssm_in.weight").rows;
    if (ZX != 2 * DI + 2 * NG * DS + NHS || NHS % NG || DI % NHS || DS % 32 || DS > 256 || KC > 8 || DI / NG > 1024) { printf("state space layout not supported\n"); return 1; }
    printf("loaded in %.1f s: %d blocks (%d state space, %d attention, %d feed forward), width %d, %.2f GiB on the GPU\n",
           std::chrono::duration<double>(hrc::now() - t0).count(), NL, n_s, n_a, n_f, E, g_vram / 1073741824.0);
    const int ASEG = (HD & (HD - 1)) == 0 && HD <= 512 ? 1024 / HD : 1;    // attention blocks of 1024 threads
    const int SPARTS = std::max(1, (DI / NHS + 15) / 16);
    if (DS > 256) { printf("state size outside what the scan kernel handles\n"); return 1; }                    // with 16 warps per block: one warp per state dimension
    auto dev = [&](size_t n) { return (float*)g_ar.get(n * 4); };
    auto devs = [&](size_t n) { return (short*)g_ar.get(n * 2); };
    const size_t M = PB, UPN = (size_t)NUmax * FEmax;
    float *x = dev(M * E), *h = dev(M * E), *o = dev(M * E), *o2 = dev(M * E), *zb = dev(M * DI), *y = dev(M * DI), *yn = dev(M * DI), *q = dev(M * AD), *att = dev(M * AD),
          *sc = dev(M * NH * CTX), *lg = dev(M * NEmax), *wts = dev(M * NUmax), *lat = dev(M * E), *upo = dev(M * UPN), *moe = dev(M * E), *shu = dev(M * SUmax),
          *logits = dev(M * V), *pv = dev(M * NBV), *hs = dev(M * E / 32 + 64), *lats = dev(M * E / 32 + 64), *ups = dev(M * UPN / 32 + 64), *shs = dev(M * SUmax / 32 + 64);
    const int XB = (getenv("NEMO_XBITS") && atoi(getenv("NEMO_XBITS")) == 16) ? 16 : 8;   // 8 bit inputs by default since 2026-12-04
    short *hq = devs(M * E), *latq = devs(M * E), *upq = devs(M * UPN), *shq = devs(M * SUmax), *ynq = devs(M * DI), *attq = devs(M * AD), *moeq = devs(M * E);
    float *yns = dev(M * DI / 32 + 64), *atts = dev(M * AD / 32 + 64), *moes = dev(M * E / 32 + 64);
    const bool DFT = dftm != nullptr;
    if (DFT && tapl.empty()) tapl = {2, 19, 36, 52, 69, 86};
    const int NT = (int)tapl.size(), DNL = DFT ? (int)KV["d.block_count"] : 0, DKV = DFT ? (int)KV["d.attention.head_count_kv"] : 0, DHD = DFT ? (int)KV["d.attention.key_length"] : 0, DKD = DKV * DHD;
    const float DEPS = DFT ? (float)KV["d.attention.layer_norm_rms_epsilon"] : 0.f, DBASE = DFT ? (float)KV["d.rope.freq_base"] : 0.f;
    float *tapd = nullptr, *tapss = nullptr, *gv = nullptr, *gn = nullptr, *gall = nullptr, *kraw = nullptr, fcs = 1.f; short* tapq = nullptr;
    std::vector<float*> dK(DNL, nullptr), dV(DNL, nullptr);
    if (DFT) {
        tapd = dev(M * NT * E); tapq = devs(M * NT * E); tapss = dev(M * NT * E / 32 + 64); gv = dev(M * E); gn = dev(M * E); gall = dev((size_t)GRING * E); kraw = dev(M * DNL * DKD);
        for (int il = 0; il < DNL; il++) { dK[il] = (float*)devs((size_t)DRING * DKD); dV[il] = (float*)devs((size_t)DRING * DKD); }
        CK(cudaMemcpy(&fcs, tn("d.fc.scale").d, 4, cudaMemcpyDeviceToHost));
    }
    // block decode buffers (8 tokens)
    const int DNH = DFT ? (int)KV["d.attention.head_count"] : 0, DQD = DNH * DHD, DFF = DFT ? (int)KV["d.feed_forward_length"] : 0, DWIN = DFT ? std::max(8, (int)KV["d.attention.sliding_window"]) : 0;
    const int DCP = DFT ? tn("d.blk.0.attn_conv_proj.weight").rows : 4, DGS = DFT ? E / (DCP / 4) : 1;
    float *dx = nullptr, *dx1 = nullptr, *dn = nullptr, *dc = nullptr, *dq = nullptr, *dkb = nullptr, *dvb = nullptr, *datt = nullptr, *dout = nullptr, *dff = nullptr, *dyn = nullptr, *dg = nullptr, *du = nullptr,
          *dh = nullptr, *dlog = nullptr, *dcs = nullptr, *dgs = nullptr, *dhs = nullptr; short *dcq = nullptr, *dgq = nullptr, *dhq = nullptr; int* dtok = nullptr;
    short *dnq = nullptr, *dattq = nullptr, *gnq = nullptr; float *dns = nullptr, *datts = nullptr, *gns = nullptr;
    std::vector<float> dsg(DNL, 1.f), dsu(DNL, 1.f), dsd(DNL, 1.f);
    if (DFT) {
        if (DWIN > 1024 || DHD > 256 || DHD & (DHD - 1) || DFF % 256) { printf("drafter sizes outside what the kernels handle\n"); return 1; }
        dx = dev(M * E); dx1 = dev(M * E); dn = dev(M * E); dc = dev(M * E); dq = dev(M * DQD); dkb = dev(M * DKD); dvb = dev(M * DKD); datt = dev(M * DQD); dout = dev(M * E); dff = dev(M * E);
        dyn = dev(M * DCP); dg = dev(M * DFF); du = dev(M * DFF); dh = dev(M * E); dlog = dev((size_t)8 * V);
        dnq = devs(M * E); dns = dev(M * E / 32 + 64); dattq = devs(M * DQD); datts = dev(M * DQD / 32 + 64); gnq = devs(M * E); gns = dev(M * E / 32 + 64);
        dcq = devs(M * E); dcs = dev(M * E / 32 + 64); dgq = devs(M * DFF); dgs = dev(M * DFF / 32 + 64); dhq = devs(M * E); dhs = dev(M * E / 32 + 64);
        CK(cudaMalloc(&dtok, 64 * 4)); CK(cudaMemset(dtok, 0, 64 * 4));
        auto sc1 = [&](const std::string& n) { float v; CK(cudaMemcpy(&v, tn(n).d, 4, cudaMemcpyDeviceToHost)); return v; };
        for (int il = 0; il < DNL; il++) { const std::string p = "d.blk." + std::to_string(il) + "."; dsg[il] = sc1(p + "ffn_gate.scale"); dsu[il] = sc1(p + "ffn_up.scale"); dsd[il] = sc1(p + "ffn_down.scale"); }
    }
    g_xb = XB; printf("inputs to the quantised matrices: %d bit integers\n", XB);
    const int CAPTOK = 1 << 16;
    int *sel, *ctl, *pi, *outtok, *ptok = nullptr; const int* etok = nullptr; CK(cudaMalloc(&sel, M * NUmax * 4)); CK(cudaMalloc(&ctl, 64 * 4)); CK(cudaMalloc(&pi, M * NBV * 4)); CK(cudaMalloc(&outtok, (size_t)CAPTOK * 4));
    CK(cudaMemset(ctl, 0, 64 * 4));
    std::vector<float*> conv(NL, nullptr), state(NL, nullptr), xcs(NL, nullptr), dts(NL, nullptr), Kc(NL, nullptr), Vc(NL, nullptr);
    std::vector<float> sin_(NL, 1.f), sout(NL, 1.f);                  // each state space projection's own scale
    const size_t CONVN = (size_t)(KC - 1 + PB) * CHN, STN = (size_t)DI * DS;
    for (int il = 0; il < NL; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (kind[il] == 0) {
            conv[il] = dev(CONVN); state[il] = dev(STN); xcs[il] = dev(M * CHN); dts[il] = dev(M * NHS);
            CK(cudaMemcpy(&sin_[il], tn(p + "ssm_in.scale").d, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&sout[il], tn(p + "ssm_out.scale").d, 4, cudaMemcpyDeviceToHost));
        }
        if (kind[il] == 1) { const int nkv = (int)kvl("attention.head_count_kv", il); Kc[il] = (float*)devs((size_t)CTX * nkv * HD); Vc[il] = (float*)devs((size_t)CTX * nkv * HD); }
    }
    std::vector<float> dumpv, hx(E), hl(V);
    auto normw = [&](int il) { return tn(il < NL ? "blk." + std::to_string(il) + ".attn_norm.weight" : std::string("output_norm.weight")).f(); };
    // one pass: slots 0..B-1 of the control block at positions ctl[C_POS].. through every block.
    // want: 0 no logits, 1 logits of every token, 2 logits of the last token only (into row 0)
    // integer copy of n values per token (n a multiple of 256) for the quantised matrices
    // attention over B tokens (slots at positions ctl[C_POS] ..): the parallel kernels when the sizes are the ones they are written for
    const int NPB = (CTX + APPB - 1) / APPB; int nkvmax = 1; for (int il = 0; il < NL; il++) if (kind[il] == 1) nkvmax = std::max(nkvmax, (int)kvl("attention.head_count_kv", il));
    const bool fastattn = HD == 128 && !(getenv("NEMO_ATTN") && atoi(getenv("NEMO_ATTN")) == 0);
    float *ainv = dev(M * NH + 64), *apout = fastattn ? dev((size_t)M * nkvmax * NPB * 2048) : nullptr;
    auto attn = [&](int B, const float* qp, const float* kc, const float* vc, float* outp, int nkv) {
        if (fastattn && NH % nkv == 0 && NH / nkv <= 16) {
            k_att1<<<dim3(B * nkv, NPB), 256, 0, g_st>>>(qp, kc, sc, ctl, CTX, NH, nkv, HD);
            k_att2<<<B * NH, 1024, 0, g_st>>>(sc, ainv, ctl, CTX, NH);
            k_att3<<<dim3(B * nkv, NPB), 256, 0, g_st>>>(vc, sc, apout, ctl, CTX, NH, nkv, HD, NPB);
            k_att4<<<B * NH, HD, 0, g_st>>>(apout, ainv, outp, ctl, NH, nkv, HD, NPB);
        } else k_attn<<<B * NH, HD * ASEG, 0, g_st>>>(qp, kc, vc, sc, outp, ctl, CTX, NH, nkv, HD);
    };
    CK(cudaMalloc(&ptok, 64 * 4)); CK(cudaMemset(ptok, 0, 64 * 4)); etok = ctl;                      // the tokens a pass embeds: the control block's slots, or a prompt chunk
    std::vector<float> tapbuf(taps ? ids.size() * tapl.size() * (size_t)E : 0); int tap_at = -1;
    auto quant = [&](const float* v, void* vq, float* vs, size_t n) { k_qx<<<(unsigned)(n / 256), 256, 0, g_st>>>(v, vq, vs, XB); };
    auto qd = [&](Seg s_, const void* vq, const float* vs) { if (s_.type != T_F32 && s_.type != T_BF16 && s_.cols % 256 == 0) { s_.xq = vq; s_.sx = vs; s_.xb = XB; } return s_; };
    auto step = [&](int B, int want, bool dmp) {
        k_embed<<<(B * E + 255) / 256, 256, 0, g_st>>>(emb.d, emb.rowb(), etok, x, E, B);
        k_rms<<<B, 1024, 0, g_st>>>(x, normw(0), h, E, EPS, 1); PF("embed");
        for (int il = 0; il < NL; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            const float* second = nullptr;
            if (DFT) for (int k = 0; k < NT; k++) if (tapl[k] == il) k_tap<<<(B * E + 255) / 256, 256, 0, g_st>>>(x, tapd, E, NT, k, B);
            if (tap_at >= 0) for (size_t k = 0; k < tapl.size(); k++) if (tapl[k] == il) for (int b = 0; b < B; b++)
                CK(cudaMemcpy(tapbuf.data() + ((size_t)(tap_at + b) * tapl.size() + k) * E, x + (size_t)b * E, (size_t)E * 4, cudaMemcpyDeviceToHost));
            quant(h, hq, hs, (size_t)B * E); PF("to integers");
            if (kind[il] == 0) {
                Seg in = qd(dense(tn(p + "ssm_in.weight"), h, E, zb, DI, sin_[il], 2), hq, hs);
                in.y2 = xcs[il]; in.p1 = conv[il]; in.p2 = tn(p + "ssm_conv1d.weight").f(); in.p3 = tn(p + "ssm_conv1d.bias").f(); in.p4 = dts[il]; in.i0 = DI; in.i1 = CHN; in.i2 = KC; in.i3 = NHS;
                job(B, {in}); PF("S: ssm_in + conv");
                k_scan<<<NHS * SPARTS, 512, 0, g_st>>>(zb, dts[il], xcs[il], state[il], tn(p + "ssm_dt.bias").f(), tn(p + "ssm_a").f(), tn(p + "ssm_d").f(), y, DI, CHN, NHS, DS, NG, B, 0, ctl); PF("S: scan");
                k_rms<<<B * NG, 1024, 0, g_st>>>(y, tn(p + "ssm_norm.weight").f(), yn, DI / NG, EPS, NG); PF("S: norm");
                quant(yn, ynq, yns, (size_t)B * DI); PF("to integers");
                job(B, {qd(dense(tn(p + "ssm_out.weight"), yn, DI, o, E, sout[il]), ynq, yns)}); PF("S: ssm_out");
            } else if (kind[il] == 1) {
                const int nkv = (int)kvl("attention.head_count_kv", il);
                Seg ks = qd(dense(tn(p + "attn_k.weight"), h, E, Kc[il], 0, 1.f, 3), hq, hs), vs = qd(dense(tn(p + "attn_v.weight"), h, E, Vc[il], 0, 1.f, 3), hq, hs); ks.ctl = ctl; vs.ctl = ctl;
                job(B, {qd(dense(tn(p + "attn_q.weight"), h, E, q, AD), hq, hs), ks, vs}); PF("A: q k v");
                attn(B, q, Kc[il], Vc[il], att, nkv); PF("A: attention");
                quant(att, attq, atts, (size_t)B * AD); PF("to integers");
                job(B, {qd(dense(tn(p + "attn_output.weight"), att, AD, o, E), attq, atts)}); PF("A: output");
            } else {
                const Ten &G = tn(p + "ffn_gate_inp.weight"), &UP = tn(p + "ffn_up_exps.weight"), &DN = tn(p + "ffn_down_exps.weight"), &SU = tn(p + "ffn_up_shexp.weight"), &SD = tn(p + "ffn_down_shexp.weight");
                const int NU = (int)kvl("expert_used_count", il), FE = UP.rows, LAT = UP.cols, SR = SU.rows;
                const bool iq = SR % 256 == 0 && LAT % 256 == 0 && FE % 256 == 0;
                if (g_prof) { job(B, {dense(G, h, E, lg, G.rows)}); PF("F: router matrix"); job(B, {qd(dense(tn(p + "ffn_latent_down.weight"), h, E, lat, LAT), hq, hs)}); PF("F: latent down"); job(B, {qd(dense(SU, h, E, shu, SR, 1.f, 1), hq, hs)}); PF("F: shared up"); }
                else job(B, {dense(G, h, E, lg, G.rows), qd(dense(tn(p + "ffn_latent_down.weight"), h, E, lat, LAT), hq, hs), qd(dense(SU, h, E, shu, SR, 1.f, 1), hq, hs)});
                k_router<<<B, 512, 0, g_st>>>(lg, tn(p + "exp_probs_b.bias").f(), sel, wts, G.rows, NU, wscale); PF("F: router pick");
                Seg up = dense(UP, lat, LAT, upo, 0); up.mode = 1; up.R = FE; up.nrows = B * NU * FE; up.sel = sel; up.i0 = NU;
                Seg dn = dense(DN, upo, FE, moe, 0); dn.mode = 2; dn.R = LAT; dn.nrows = B * LAT; dn.sel = sel; dn.p0 = wts; dn.i0 = NU;
                Seg sd = dense(SD, shu, SR, o2, E);
                if (iq) { quant(lat, latq, lats, (size_t)B * LAT); up = qd(up, latq, lats); } PF("to integers");
                job(1, {up}); PF("F: experts up");
                if (iq) { quant(upo, upq, ups, (size_t)B * NU * FE); quant(shu, shq, shs, (size_t)B * SR); dn = qd(dn, upq, ups); sd = qd(sd, shq, shs); } PF("to integers");
                if (g_prof) { job(B, {dn}); PF("F: experts down"); job(B, {sd}); PF("F: shared down"); } else job(B, {dn, sd});
                if (LAT % 256 == 0) quant(moe, moeq, moes, (size_t)B * LAT); PF("to integers");
                job(B, {qd(dense(tn(p + "ffn_latent_up.weight"), moe, LAT, o, E), moeq, moes)}); PF("F: latent up");
                second = o2;
            }
            k_addnorm<<<B, 1024, 0, g_st>>>(x, o, second, normw(il + 1), h, E, EPS); PF("add + norm");
            if (dmp) { CK(cudaMemcpy(hx.data(), x + (size_t)(B - 1) * E, (size_t)E * 4, cudaMemcpyDeviceToHost)); dumpv.insert(dumpv.end(), hx.begin(), hx.end()); }
        }
        if (want) quant(h, hq, hs, (size_t)B * E);
        if (want == 1) job(B, {qd(dense(outw, h, E, logits, V), hq, hs)});
        if (want == 2) job(1, {qd(dense(outw, h + (size_t)(B - 1) * E, E, logits, V), (const char*)hq + (size_t)(B - 1) * E * (XB / 8), hs + (size_t)(B - 1) * (E / 32))});
        PF("logits");
    };
    // the model's pick after each of the B tokens, then which drafts are kept
    auto pick = [&](int B) {
        k_amax1<<<dim3(NBV, B), 1024, 0, g_st>>>(logits, V, pv, pi, NBV);
        k_amax2<<<B, 1024, 0, g_st>>>(pv, pi, NBV, ctl);
        k_accept<<<1, 1, 0, g_st>>>(ctl, outtok, B - 1, CAPTOK);
    };
    // the state space blocks take in the first ctl[C_NCOMMIT] tokens of the pass that just ran
    auto commit = [&]() {
        for (int il = 0; il < NL; il++) if (kind[il] == 0) {
            const std::string p = "blk." + std::to_string(il) + ".";
            k_cconv<<<(CHN + 255) / 256, 256, 0, g_st>>>(conv[il], CHN, KC, ctl);
            k_scan<<<NHS * SPARTS, 512, 0, g_st>>>(zb, dts[il], xcs[il], state[il], tn(p + "ssm_dt.bias").f(), tn(p + "ssm_a").f(), tn(p + "ssm_d").f(), y, DI, CHN, NHS, DS, NG, PB, 1, ctl);
        }
    };
    // drafter, inject: the taps of the B tokens of the pass that just ran -> context features, keys and values at their positions
    auto inject = [&](int B, const float* tsrc = nullptr) {
        if (!DFT) return;
        const float* tp = tsrc ? tsrc : tapd;
        quant(tp, tapq, tapss, (size_t)B * NT * E);
        job(B, {qd(dense(tn("d.fc.weight"), tp, NT * E, gv, E, fcs), tapq, tapss)});
        k_rms<<<B, 1024, 0, g_st>>>(gv, tn("d.enc.output_norm.weight").f(), gn, E, DEPS, 1);
        k_put<<<(B * E + 255) / 256, 256, 0, g_st>>>(gn, gall, E, B, ctl);
        quant(gn, gnq, gns, (size_t)B * E);
        for (int il = 0; il < DNL; il++) {
            const std::string p = "d.blk." + std::to_string(il) + "."; float* kr = kraw + (size_t)il * M * DKD;
            Seg vs = qd(dense(tn(p + "attn_v.weight"), gn, E, dV[il], 0, 1.f, 3), gnq, gns); vs.ctl = ctl; vs.i0 = DRING;
            job(B, {qd(dense(tn(p + "attn_k.weight"), gn, E, kr, DKD), gnq, gns), vs});
            k_dkey<<<B * DKV, DHD, 0, g_st>>>(kr, tn(p + "attn_k_norm.weight").f(), dK[il], ctl, DKV, DHD, DEPS, DBASE);
        }
    };
    // drafter, block decode: tokens dtok[0..7] at positions ctl[C_POS] .., logits of the 8 positions in dlog, final hidden states in dh
    auto dblock = [&]() {
        const int B8 = 8; const unsigned gE = (B8 * E + 255) / 256;
        k_embed<<<gE, 256, 0, g_st>>>(emb.d, emb.rowb(), dtok, dx, E, B8);
        for (int il = 0; il < DNL; il++) {
            const std::string p = "d.blk." + std::to_string(il) + ".";
            k_rms<<<B8, 1024, 0, g_st>>>(dx, tn(p + "attn_norm.weight").f(), dn, E, DEPS, 1);
            quant(dn, dnq, dns, (size_t)B8 * E);
            job(B8, {qd(dense(tn(p + "attn_conv_proj.weight"), dn, E, dyn, DCP), dnq, dns)});
            k_dconv<<<gE, 256, 0, g_st>>>(dn, dyn, tn(p + "attn_conv_base").f(), nullptr, dc, E, DGS, 0, B8);
            quant(dc, dcq, dcs, (size_t)B8 * E);
            job(B8, {qd(dense(tn(p + "attn_q.weight"), dc, E, dq, DQD), dcq, dcs), qd(dense(tn(p + "attn_k.weight"), dc, E, dkb, DKD), dcq, dcs), qd(dense(tn(p + "attn_v.weight"), dc, E, dvb, DKD), dcq, dcs)});
            k_dqn<<<B8 * DNH, DHD, 0, g_st>>>(dq, tn(p + "attn_q_norm.weight").f(), ctl, DNH, DHD, DEPS, DBASE);
            k_dqn<<<B8 * DKV, DHD, 0, g_st>>>(dkb, tn(p + "attn_k_norm.weight").f(), ctl, DKV, DHD, DEPS, DBASE);
            k_dattn<<<B8 * DNH, DHD, 0, g_st>>>(dq, dK[il], dV[il], dkb, dvb, tn(p + "attn_sinks.weight").f(), datt, ctl, DNH, DKV, DHD, B8, DWIN);
            quant(datt, dattq, datts, (size_t)B8 * DQD);
            job(B8, {qd(dense(tn(p + "attn_output.weight"), datt, DQD, dout, E), dattq, datts)});
            k_dconv<<<gE, 256, 0, g_st>>>(dout, dyn, tn(p + "attn_conv_base").f(), dx, dx1, E, DGS, 1, B8);
            k_rms<<<B8, 1024, 0, g_st>>>(dx1, tn(p + "ffn_norm.weight").f(), dn, E, DEPS, 1);
            quant(dn, dnq, dns, (size_t)B8 * E);
            job(B8, {qd(dense(tn(p + "ffn_conv_proj.weight"), dn, E, dyn, DCP), dnq, dns)});
            k_dconv<<<gE, 256, 0, g_st>>>(dn, dyn, tn(p + "ffn_conv_base").f(), nullptr, dc, E, DGS, 0, B8);
            quant(dc, dcq, dcs, (size_t)B8 * E);
            job(B8, {qd(dense(tn(p + "ffn_gate.weight"), dc, E, dg, DFF, dsg[il]), dcq, dcs), qd(dense(tn(p + "ffn_up.weight"), dc, E, du, DFF, dsu[il]), dcq, dcs)});
            k_dgate<<<(B8 * DFF + 255) / 256, 256, 0, g_st>>>(dg, du, B8 * DFF);
            quant(dg, dgq, dgs, (size_t)B8 * DFF);
            job(B8, {qd(dense(tn(p + "ffn_down.weight"), dg, DFF, dff, E, dsd[il]), dgq, dgs)});
            k_dconv<<<gE, 256, 0, g_st>>>(dff, dyn, tn(p + "ffn_conv_base").f(), dx1, dx, E, DGS, 1, B8);
        }
        k_rms<<<B8, 1024, 0, g_st>>>(dx, tn("d.output_norm.weight").f(), dh, E, DEPS, 1);
        quant(dh, dhq, dhs, (size_t)B8 * E);
        job(B8 - 1, {qd(dense(outw, dh + E, E, dlog + V, V), (const char*)dhq + (size_t)E * (XB / 8), dhs + E / 32)});   // the first block token is the known one
    };
    // drafter, corrector: sizes from the tensors (vector eps 1e-4 and logit scale 8 are the file's values)
    const int LK = DFT ? tn("d.lilicorr.rank_embedding.weight").rows : 1, LS = DFT ? tn("d.lilicorr.slot_embedding.weight").rows : 1, LHID = DFT ? tn("d.lilicorr.rank_embedding.weight").cols : 1024,
              LHEADS = DFT ? tn("d.lilicorr.attention_bias.bias").ne : 1, LF = DFT ? tn("d.lilicorr.out_head.weight").rows : 1024, LN = LK * LS;
    int LL = 0; while (DFT && TT.count("d.lilicorr.layers." + std::to_string(LL) + ".attn.in_proj.weight")) LL++;
    const float VEPS = 1e-4f, LSC = 8.f; const int LMLP = DFT && LL ? tn("d.blk." + std::to_string(DNL) + ".ffn_up.weight").rows : 1;
    float *lemb = nullptr, *lts = nullptr, *lfs = nullptr, *lf1 = nullptr, *lx = nullptr, *la = nullptr, *lo = nullptr, *lxo = nullptr, *lps = nullptr, *lqkv = nullptr, *lm = nullptr, *lfin = nullptr, *lfac = nullptr,
          *lvo = nullptr, *lvi = nullptr, *ganc = nullptr, *lanc = nullptr, *lan = nullptr, *lao = nullptr, *llp = nullptr; int* lcand = nullptr;
    std::map<std::string, float> dscm;
    if (DFT) {
        if (LK > 8 || LS != 7 || LHID != 1024 || LF != 1024 || LN > 64 || LHID / LHEADS > 256) { printf("corrector sizes outside what the kernels handle\n"); return 1; }
        lemb = dev((size_t)LN * E); lts = dev(LN * LHID); lfs = dev(LN * LHID); lf1 = dev(LN * LHID); lx = dev(LN * LHID); la = dev(LN * LHID); lo = dev(LN * LHID); lxo = dev(LN * LHID); lps = dev(LS * LHID);
        lqkv = dev(LN * 3 * LHID); lm = dev((size_t)LN * LMLP); lfin = dev(LN * 3 * LHID); lfac = dev(LN * LHID); lvo = dev(LN * LF); lvi = dev(LN * LF);
        ganc = dev(E); lanc = dev(LHID); lan = dev(LHID); lao = dev(LF); llp = dev(64); CK(cudaMalloc(&lcand, 64 * 4)); CK(cudaMemset(lcand, 0, 64 * 4));
        for (auto& kv : TT) if (kv.first.compare(0, 2, "d.") == 0 && kv.first.size() > 6 && kv.first.compare(kv.first.size() - 6, 6, ".scale") == 0 && kv.second.d) { float v; CK(cudaMemcpy(&v, kv.second.d, 4, cudaMemcpyDeviceToHost)); dscm[kv.first] = v; }
    }
    auto mm = [&](const std::string& base, const float* xin, float* yout, int N, int act, int add) {
        const Ten& W = tn(base + ".weight"); auto b = TT.find(base + ".bias"); auto s = dscm.find(base + ".scale");
        if (W.type != T_F32) { printf("%s is not stored as floats\n", base.c_str()); DIE(); }
        k_mm<<<(((N + 7) / 8) * W.rows + 7) / 8, 256, 0, g_st>>>(W.f(), xin, yout, b != TT.end() ? b->second.f() : nullptr, s != dscm.end() ? s->second : 1.f, W.rows, W.cols, N, act, add);
    };
    // one draft call: block decode from the pending token, the corrector, the walk. Drafts land in slots 1.. and ctl[C_ND]
    auto ddraft = [&]() {
        const std::string fb = "d.blk." + std::to_string(DNL + LL) + ".", L = "d.lilicorr."; const int hd = LHID / LHEADS;
        k_dtok<<<1, 32, 0, g_st>>>(ctl, dtok, DMASK);
        dblock();
        k_dtop<<<LS, 1024, 0, g_st>>>(dlog, V, LK, lcand, llp);
        k_embed<<<(LN * E + 255) / 256, 256, 0, g_st>>>(emb.d, emb.rowb(), lcand, lemb, E, LN);
        mm(L + "token_proj", lemb, lts, LN, 0, 0);
        mm(L + "pass_hidden_proj", dh + E, lps, LS, 0, 0);
        k_dfeat<<<LN, 1024, 0, g_st>>>(llp, tn(fb + "ffn_norm.weight").f(), tn(fb + "ffn_norm.bias").f(), tn(fb + "ffn_up.weight").f(), tn(fb + "ffn_up.bias").f(), lf1, LK, LHID);
        mm(fb + "ffn_down", lf1, lfs, LN, 0, 0);
        k_dnode<<<(LN * LHID + 255) / 256, 256, 0, g_st>>>(lts, lfs, lps, tn(L + "slot_embedding.weight").f(), tn(L + "rank_embedding.weight").f(), lx, LK, LHID, LN);
        k_get<<<(E + 255) / 256, 256, 0, g_st>>>(gall, ganc, ctl, E);
        mm(L + "context_proj", ganc, lanc, 1, 0, 0);
        for (int i = 0; i < LL; i++) {
            const std::string b = "d.blk." + std::to_string(DNL + i) + ".";
            k_rms<<<LN, 1024, 0, g_st>>>(lx, tn(b + "attn_norm.weight").f(), la, LHID, DEPS, 1);
            mm(L + "layers." + std::to_string(i) + ".attn.in_proj", la, lqkv, LN, 0, 0);
            k_lattn<<<LN * LHEADS, hd, 0, g_st>>>(lqkv, tn(L + "attention_bias.bias").f(), lo, LN, LHEADS, hd, LHID);
            mm(b + "attn_output", lo, lx, LN, 0, 1);
            k_rms<<<LN, 1024, 0, g_st>>>(lx, tn(b + "ffn_norm.weight").f(), la, LHID, DEPS, 1);
            mm(b + "ffn_up", la, lm, LN, 1, 0);
            mm(b + "ffn_down", lm, lx, LN, 0, 1);
        }
        k_rms<<<LN, 1024, 0, g_st>>>(lx, tn(L + "output_norm.weight").f(), lxo, LHID, DEPS, 1);
        k_rms<<<1, 1024, 0, g_st>>>(lanc, tn(L + "anchor_norm.weight").f(), lan, LHID, DEPS, 1);
        k_dfin<<<(LN * 3 * LHID + 255) / 256, 256, 0, g_st>>>(lxo, lan, lfin, LHID, LN);
        mm(L + "factor_input_proj", lfin, lfac, LN, 1, 0);
        mm(L + "out_head", lfac, lvo, LN, 0, 0); mm(L + "in_head", lfac, lvi, LN, 0, 0); mm(L + "anchor_out_head", lan, lao, 1, 0, 0);
        k_l2<<<LN, 1024, 0, g_st>>>(lvo, LF, VEPS); k_l2<<<LN, 1024, 0, g_st>>>(lvi, LF, VEPS); k_l2<<<1, 1024, 0, g_st>>>(lao, LF, VEPS);
        k_dwalk<<<1, 1024, 0, g_st>>>(lvi, lvo, lao, lcand, ctl, LS, LK, LF, LSC, PMIN, DMAX);
    };
    auto setctl = [&](int at, int v) { CK(cudaMemcpy(ctl + at, &v, 4, cudaMemcpyHostToDevice)); };
    // the prompt from the start: chunks of up to `chunk` tokens, logits for the last token, then the first pick
    auto prompt = [&](bool dmp) {
        for (int il = 0; il < NL; il++) if (kind[il] == 0) { CK(cudaMemset(conv[il], 0, CONVN * 4)); CK(cudaMemset(state[il], 0, STN * 4)); }
        CK(cudaMemset(ctl, 0, 64 * 4));
        const int n = (int)ids.size();
        for (int i = 0; i < n;) {
            const int B = std::min(chunk, n - i); const bool last = i + B == n;
            int c[16]; memset(c, 0, sizeof c); for (int b = 0; b < B; b++) c[C_TOK + b] = ids[i + b]; c[C_POS] = i;
            CK(cudaMemcpy(ctl, c, 10 * 4, cudaMemcpyHostToDevice));
            tap_at = taps ? i : -1;
            step(B, last ? 2 : 0, dmp && last);
            tap_at = -1;
            inject(B);
            setctl(C_NCOMMIT, B); commit();
            i += B;
        }
        CK(cudaDeviceSynchronize());
    };
    auto first_pick = [&]() { setctl(C_POS, (int)ids.size() - 1); setctl(C_CNT, 0); pick(1); CK(cudaDeviceSynchronize()); };
    cudaStream_t sst; CK(cudaStreamCreate(&sst));
    struct G { cudaGraph_t gr; cudaGraphExec_t ge; bool ok = false; } gs[6 * MAXB]; bool wdraft = false; int gmode = 0;   // gmode 0: a whole greedy cycle; 1: pass and inject only; 2: state forward, then a draft call
    auto graph = [&](int nd) -> G& {                                  // one cycle with nd drafts: pass, picks, state brought forward
        G& g = gs[nd + (wdraft ? MAXB : 0) + gmode * 2 * MAXB];
        if (!g.ok) {
            g_st = sst;
            CK(cudaStreamBeginCapture(sst, cudaStreamCaptureModeGlobal));
            if (gmode == 0) { step(nd + 1, 1, false); inject(nd + 1); pick(nd + 1); commit(); if (wdraft) ddraft(); }
            else if (gmode == 1) { step(nd + 1, 1, false); inject(nd + 1); }
            else { commit(); ddraft(); }
            CK(cudaStreamEndCapture(sst, &g.gr));
            g_st = 0;
            CK(cudaGraphInstantiate(&g.ge, g.gr, 0)); g.ok = true;
        }
        return g;
    };
    if (srv) {                                                        // library mode: commands from the caller's threads, run here
        struct Snap { int pos = -1; std::vector<float> d; } snaps[4];
        const int pchunk = getenv("NEMO_PCHUNK") ? std::min((int)PB, atoi(getenv("NEMO_PCHUNK"))) : (int)PB;
        int pos = 0; bool spec = true; long long stt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        std::vector<float> hlog(V); std::vector<int> order(V), tbuf;
        auto reset = [&]() {
            for (int il = 0; il < NL; il++) if (kind[il] == 0) { CK(cudaMemset(conv[il], 0, CONVN * 4)); CK(cudaMemset(state[il], 0, STN * 4)); }
            CK(cudaMemset(ctl, 0, 64 * 4)); pos = 0;
        };
        // ---- prompt path: chunks of up to PT tokens
        const int PT = getenv("NEMO_PT") ? std::max(64, std::min(1024, atoi(getenv("NEMO_PT")))) : 512, PMIN_T = getenv("NEMO_PMIN_T") ? atoi(getenv("NEMO_PMIN_T")) : 64; bool ppath = !(getenv("NEMO_PPATH") && atoi(getenv("NEMO_PPATH")) == 0);
        int LATm = 0; size_t wmax = 0;
        for (int il = 0; il < NL; il++) {
            const std::string p = "blk." + std::to_string(il) + ".";
            for (const char* nm : {"ssm_in.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate_inp.weight", "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
                auto it = TT.find(p + nm); if (it == TT.end()) continue;
                wmax = std::max(wmax, (size_t)it->second.rows * it->second.cols);
                if ((it->second.type == T_NV4 || it->second.type == T_IQ2) && it->second.cols % 256) ppath = false;
            }
            if (kind[il] == 2) { const Ten &UP = tn(p + "ffn_up_exps.weight"), &DN = tn(p + "ffn_down_exps.weight"); LATm = std::max(LATm, UP.cols); if (UP.type == T_F32 || DN.type == T_F32 || UP.cols % 256 || UP.rows % 256) ppath = false; }
        }
        const int GMAX = NEmax + PT * NUmax / 8 + 8; const size_t SLAB = (size_t)16 << 20;
        cublasHandle_t cbh = nullptr; float *px = nullptr, *ph = nullptr, *po = nullptr, *po2 = nullptr, *pm = nullptr, *pG = nullptr, *pzb = nullptr, *py = nullptr, *pyn = nullptr, *pdts = nullptr, *pxcs = nullptr, *pconv = nullptr,
            *pq = nullptr, *patt = nullptr, *plg = nullptr, *pwts = nullptr, *plat = nullptr, *pmoe = nullptr, *pshu = nullptr, *plats = nullptr, *glats = nullptr, *gup = nullptr, *gups = nullptr, *gdn = nullptr, *ptapd = nullptr;
        __half *ph16 = nullptr, *pw16 = nullptr; short *platq = nullptr, *glatq = nullptr, *gupq = nullptr; int *psel = nullptr, *gexp = nullptr, *gslot = nullptr, *gpos = nullptr, *ptk = nullptr;
        std::vector<int> hsel((size_t)PT * NUmax), gexp_h, gslot_h, gpos_h((size_t)PT * NUmax); std::vector<std::vector<int>> bk(NEmax);
        if (ppath) {
            if (cublasCreate(&cbh) != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS did not start\n"); return 1; }
            cublasSetStream(cbh, 0);
            const size_t T_ = PT, HW = std::max(std::max((size_t)E, (size_t)DI), std::max((size_t)AD, (size_t)SUmax));
            px = dev(T_ * E); ph = dev(T_ * E); po = dev(T_ * E); po2 = dev(T_ * E); pm = dev(T_); pG = dev(T_ * std::max((size_t)ZX, HW)); pzb = dev(T_ * DI); py = dev(T_ * DI); pyn = dev(T_ * DI); pdts = dev(T_ * NHS);
            pxcs = dev(T_ * CHN); pconv = dev((size_t)(KC - 1 + PT) * CHN); pq = dev(T_ * AD); patt = dev(T_ * AD); plg = dev(T_ * std::max(NEmax, 1)); pwts = dev(T_ * NUmax); plat = dev(T_ * E); pmoe = dev(T_ * E); pshu = dev(T_ * std::max(SUmax, 1));
            plats = dev(T_ * E / 32 + 64); platq = devs(T_ * E); ph16 = (__half*)devs(T_ * HW); pw16 = (__half*)devs(std::min(wmax, SLAB) + 8 * 8192 + 64);
            glatq = devs(T_ * NUmax * LATm); glats = dev(T_ * NUmax * LATm / 32 + 64); gup = dev(T_ * NUmax * FEmax); gupq = devs(T_ * NUmax * FEmax); gups = dev(T_ * NUmax * FEmax / 32 + 64); gdn = dev(T_ * NUmax * LATm);
            CK(cudaMalloc(&psel, T_ * NUmax * 4)); CK(cudaMalloc(&gexp, (size_t)(GMAX + PT * NUmax) * 4)); CK(cudaMalloc(&gslot, T_ * NUmax * 4)); CK(cudaMalloc(&gpos, T_ * NUmax * 4)); CK(cudaMalloc(&ptk, T_ * 4));
            if (DFT) ptapd = dev(T_ * NT * E);
        }
        const int G16 = getenv("NEMO_G16") && atoi(getenv("NEMO_G16")) ? 1 : 0;
        auto gemm = [&](const Ten& W, int T, float* out) {              // out [T][rows] = W . ph16 [T][cols]
            const float one = 1.f, zero = 0.f; const int RS = std::max(8, (int)(SLAB / W.cols) / 8 * 8);   // in slabs of rows, to keep the half precision copy small
            for (int r0 = 0; r0 < W.rows; r0 += RS) {
                const int nr = std::min(RS, W.rows - r0);
                k_deq<<<(nr + 7) / 8, 256, 0, g_st>>>(W.type, W.d + (size_t)r0 * W.rowb(), W.rowb(), W.cols, nr, pw16);
                const cublasStatus_t s = cublasGemmEx(cbh, CUBLAS_OP_T, CUBLAS_OP_N, nr, T, W.cols, &one, pw16, CUDA_R_16F, W.cols, ph16, CUDA_R_16F, W.cols, &zero, G16 ? (void*)((__half*)out + r0) : (void*)(out + r0), G16 ? CUDA_R_16F : CUDA_R_32F, W.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (s != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS error %d\n", (int)s); DIE(); }
            }
        };
        auto pout = [&](float scale, float* out, int R, int T, int sq) { k_pout<<<(unsigned)(((size_t)T * R + 255) / 256), 256, 0, g_st>>>(pG, pm, scale, out, R, T, sq, G16); };
        auto pstep = [&](const int* toks, int T, int want) {
            const int pc[2] = { pos, 0 };
            CK(cudaMemcpy(ptk, toks, (size_t)T * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ctl + C_POS, pc, 8, cudaMemcpyHostToDevice));
            k_embed<<<(T * E + 255) / 256, 256, 0, g_st>>>(emb.d, emb.rowb(), ptk, px, E, T);
            k_rms<<<T, 1024, 0, g_st>>>(px, normw(0), ph, E, EPS, 1);
            for (int il = 0; il < NL; il++) {
                const std::string p = "blk." + std::to_string(il) + "."; const float* second = nullptr;
                if (DFT) for (int k = 0; k < NT; k++) if (tapl[k] == il) k_tap<<<(T * E + 255) / 256, 256, 0, g_st>>>(px, ptapd, E, NT, k, T);
                k_f2h<<<T, 1024, 0, g_st>>>(ph, ph16, pm, E); PF("to half");
                if (kind[il] == 0) {
                    gemm(tn(p + "ssm_in.weight"), T, pG); PF("S: ssm_in multiply");
                    k_copy<<<((KC - 1) * CHN + 255) / 256, 256, 0, g_st>>>(conv[il], pconv, (KC - 1) * CHN);
                    k_pssm1<<<(unsigned)(((size_t)T * ZX + 255) / 256), 256, 0, g_st>>>(pG, pm, sin_[il], pzb, pdts, pconv, DI, CHN, KC, NHS, T, G16);
                    k_pssm2<<<(unsigned)(((size_t)T * CHN + 255) / 256), 256, 0, g_st>>>(pconv, tn(p + "ssm_conv1d.weight").f(), tn(p + "ssm_conv1d.bias").f(), pxcs, CHN, KC, T);
                    k_copy<<<((KC - 1) * CHN + 255) / 256, 256, 0, g_st>>>(pconv + (size_t)T * CHN, conv[il], (KC - 1) * CHN); PF("S: conv");
                    k_scan<<<NHS * SPARTS, 512, 0, g_st>>>(pzb, pdts, pxcs, state[il], tn(p + "ssm_dt.bias").f(), tn(p + "ssm_a").f(), tn(p + "ssm_d").f(), py, DI, CHN, NHS, DS, NG, T, 2, ctl); PF("S: scan");
                    k_rms<<<T * NG, 1024, 0, g_st>>>(py, tn(p + "ssm_norm.weight").f(), pyn, DI / NG, EPS, NG);
                    k_f2h<<<T, 1024, 0, g_st>>>(pyn, ph16, pm, DI); PF("S: norm, to half");
                    gemm(tn(p + "ssm_out.weight"), T, pG); pout(sout[il], po, E, T, 0); PF("S: ssm_out multiply");
                } else if (kind[il] == 1) {
                    const int nkv = (int)kvl("attention.head_count_kv", il), KR = nkv * HD;
                    gemm(tn(p + "attn_q.weight"), T, pG); pout(1.f, pq, AD, T, 0);
                    gemm(tn(p + "attn_k.weight"), T, pG); k_pcache<<<(T * KR + 255) / 256, 256, 0, g_st>>>(pG, pm, Kc[il], KR, T, pos, G16);
                    gemm(tn(p + "attn_v.weight"), T, pG); k_pcache<<<(T * KR + 255) / 256, 256, 0, g_st>>>(pG, pm, Vc[il], KR, T, pos, G16);
                    for (int off = 0; off < T; off += PB) {
                        const int nb = std::min((int)PB, T - off); setctl(C_POS, pos + off);
                        attn(nb, pq + (size_t)off * AD, Kc[il], Vc[il], patt + (size_t)off * AD, nkv);
                    }
                    setctl(C_POS, pos);
                    k_f2h<<<T, 1024, 0, g_st>>>(patt, ph16, pm, AD);
                    gemm(tn(p + "attn_output.weight"), T, pG); pout(1.f, po, E, T, 0); PF("A: all");
                } else {
                    const Ten &G = tn(p + "ffn_gate_inp.weight"), &UP = tn(p + "ffn_up_exps.weight"), &DN = tn(p + "ffn_down_exps.weight"), &SU = tn(p + "ffn_up_shexp.weight"), &SD = tn(p + "ffn_down_shexp.weight");
                    const int NU = (int)kvl("expert_used_count", il), FE = UP.rows, LAT = UP.cols, SR = SU.rows;
                    gemm(G, T, pG); pout(1.f, plg, G.rows, T, 0);
                    gemm(tn(p + "ffn_latent_down.weight"), T, pG); pout(1.f, plat, LAT, T, 0);
                    gemm(SU, T, pG); pout(1.f, pshu, SR, T, 1); PF("F: gate, latent down, shared up");
                    k_router<<<T, 512, 0, g_st>>>(plg, tn(p + "exp_probs_b.bias").f(), psel, pwts, G.rows, NU, wscale);
                    quant(plat, platq, plats, (size_t)T * LAT);
                    CK(cudaMemcpy(hsel.data(), psel, (size_t)T * NU * 4, cudaMemcpyDeviceToHost));       // tokens grouped by expert, 8 to a group
                    for (auto& b2 : bk) b2.clear();
                    for (int sl = 0; sl < T * NU; sl++) bk[hsel[sl]].push_back(sl);
                    gexp_h.clear(); gslot_h.clear();                                    // an expert with n tokens: n / 8 groups of 8, then 4, 2, 1 by the bits of n % 8
                    int cbase[4], cgrp[4], cnum[4]; static const int CS[4] = {8, 4, 2, 1};
                    auto addgroup = [&](int e2, int i2, int nb) { gexp_h.push_back(e2); for (int j = 0; j < nb; j++) { const int sl = bk[e2][i2 + j]; gpos_h[sl] = (int)gslot_h.size(); gslot_h.push_back(sl); } };
                    for (int ci = 0; ci < 4; ci++) {
                        const int nbk = CS[ci]; cbase[ci] = (int)gslot_h.size(); cgrp[ci] = (int)gexp_h.size();
                        for (int e2 = 0; e2 < (int)bk.size(); e2++) {
                            const int n = (int)bk[e2].size(), r = n % 8;
                            if (nbk == 8) { for (int i2 = 0; i2 + 8 <= n; i2 += 8) addgroup(e2, i2, 8); }
                            else if (r & nbk) addgroup(e2, n - r + (r & ~(2 * nbk - 1) & 7), nbk);
                        }
                        cnum[ci] = (int)gexp_h.size() - cgrp[ci];
                    }
                    const int ng = (int)gexp_h.size(), nmem = (int)gslot_h.size(), XS = XB / 8; PF("F: router, groups on the host");
                    CK(cudaMemcpy(gexp, gexp_h.data(), (size_t)ng * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gslot, gslot_h.data(), (size_t)nmem * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gpos, gpos_h.data(), (size_t)T * NU * 4, cudaMemcpyHostToDevice));
                    k_ggather<<<(unsigned)(((size_t)nmem * LAT + 255) / 256), 256, 0, g_st>>>(platq, plats, glatq, glats, gslot, NU, LAT, XB, nmem);
                    for (int ci = 0; ci < 4; ci++) if (cnum[ci]) {
                        Seg up = dense(UP, nullptr, LAT, gup + (size_t)cbase[ci] * FE, 0); up.mode = 3; up.post = 1; up.R = FE; up.nrows = cnum[ci] * FE; up.sel = gexp + cgrp[ci];
                        up.xq = (const char*)glatq + (size_t)cbase[ci] * LAT * XS; up.sx = glats + (size_t)cbase[ci] * (LAT / 32); up.xb = XB;
                        job(CS[ci], {up});
                    }
                    quant(gup, gupq, gups, (size_t)nmem * FE); PF("F: experts up");
                    for (int ci = 0; ci < 4; ci++) if (cnum[ci]) {
                        Seg dn = dense(DN, nullptr, FE, gdn + (size_t)cbase[ci] * LAT, 0); dn.mode = 3; dn.R = LAT; dn.nrows = cnum[ci] * LAT; dn.sel = gexp + cgrp[ci];
                        dn.xq = (const char*)gupq + (size_t)cbase[ci] * FE * XS; dn.sx = gups + (size_t)cbase[ci] * (FE / 32); dn.xb = XB;
                        job(CS[ci], {dn});
                    }
                    k_gsum<<<(T * LAT + 255) / 256, 256, 0, g_st>>>(gdn, gpos, pwts, pmoe, NU, LAT, T); PF("F: experts down");
                    k_f2h<<<T, 1024, 0, g_st>>>(pshu, ph16, pm, SR);
                    gemm(SD, T, pG); pout(1.f, po2, E, T, 0); PF("F: shared down");
                    k_f2h<<<T, 1024, 0, g_st>>>(pmoe, ph16, pm, LAT);
                    gemm(tn(p + "ffn_latent_up.weight"), T, pG); pout(1.f, po, E, T, 0); PF("F: latent up");
                    second = po2;
                }
                k_addnorm<<<T, 1024, 0, g_st>>>(px, po, second, normw(il + 1), ph, E, EPS); PF("add + norm");
            }
            if (want) { quant(ph + (size_t)(T - 1) * E, hq, hs, (size_t)E); job(1, {qd(dense(outw, ph + (size_t)(T - 1) * E, E, logits, V), hq, hs)}); }
            if (DFT) {
                for (int off = 0; off < T;) { const int rem = T - off, nb = std::min((int)MAXB, rem); setctl(C_POS, pos + off); inject(nb, ptapd + (size_t)off * NT * E); off += nb; }
                setctl(C_POS, pos);
            }
            PF("inject, logits");
        };
        auto feed = [&](const int* fi, int n, int want) -> int {
            if (pos + n + 2 * MAXB + 8 > CTX) { g_err = "the context is full"; return -1; }
            for (int i = 0; i < n; i++) if (fi[i] < 0 || fi[i] >= V) { g_err = "token id out of range"; return -1; }
            int i0 = 0;
            const bool pprof = getenv("NEMO_PPROF") != nullptr; int nch = 0;
            if (pprof && ppath && n >= PMIN_T) { CK(cudaDeviceSynchronize()); g_pt.clear(); g_prof = 1; g_pl = hrc::now(); }
            while (ppath && n - i0 >= PMIN_T) { const int T = std::min(n - i0, PT); pstep(fi + i0, T, want && i0 + T == n); i0 += T; pos += T; nch++; }
            if (g_prof) { g_prof = 0; double tot = 0; for (auto& kv : g_pt) tot += kv.second; printf("chunk path: %d tokens in %d chunks, %.1f ms\n", i0, nch, tot * 1000); for (auto& kv : g_pt) printf("  %-34s %8.2f ms\n", kv.first.c_str(), kv.second * 1000); fflush(stdout); }
            for (int i = i0; i < n;) {
                const int rem = n - i, B = rem >= 32 && pchunk >= 32 ? 32 : rem >= 16 && pchunk >= 16 ? 16 : std::min((int)MAXB, rem); const bool last = i + B == n;
                const int pc[2] = { pos, 0 };
                CK(cudaMemcpy(ptok, fi + i, (size_t)B * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ctl + C_POS, pc, 8, cudaMemcpyHostToDevice));
                etok = ptok; step(B, last && want ? 2 : 0, false); etok = ctl; inject(B); setctl(C_NCOMMIT, B); commit();
                i += B; pos += B;
            }
            CK(cudaDeviceSynchronize()); return 0;
        };
        auto sample = [&](const Cmd& c, std::mt19937_64& rng) -> int {   // from hlog: temperature, top k, min p, top p
            const int K = std::min(V, c.top_k > 0 ? c.top_k : 1024);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int x, int y) { return hlog[x] > hlog[y] || (hlog[x] == hlog[y] && x < y); });
            std::vector<double> pr(K); double sum = 0; const double mx = hlog[order[0]];
            for (int i = 0; i < K; i++) { pr[i] = exp((hlog[order[i]] - mx) / c.temp); sum += pr[i]; }
            int keep = K; double cum = 0;
            for (int i = 0; i < K; i++) { const double pi_ = pr[i] / sum; if (i > 0 && c.min_p > 0.f && pi_ < c.min_p * (pr[0] / sum)) { keep = i; break; } cum += pi_; if (c.top_p > 0.f && c.top_p < 1.f && cum >= c.top_p) { keep = i + 1; break; } }
            double s2 = 0; for (int i = 0; i < keep; i++) s2 += pr[i];
            double r = std::uniform_real_distribution<double>(0.0, s2)(rng);
            for (int i = 0; i < keep; i++) { r -= pr[i]; if (r <= 0) return order[i]; }
            return order[keep - 1];
        };
        auto generate = [&](Cmd& c) -> int {
            if (c.n_max <= 0) return 0;
            int made = 0; bool halt = false;
            auto emit = [&](int tk) { if (made < c.n_max) c.out[made++] = tk; if (c.cb && c.cb(tk, c.user)) halt = true; for (int q = 0; q < c.n_stop; q++) if (tk == c.stop[q]) halt = true; };
            if (c.temp > 0.f) {                                       // sampled
                std::mt19937_64 rng(c.seed ? c.seed : std::random_device{}());
                CK(cudaMemcpy(hlog.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
                int tk = sample(c, rng); emit(tk); stt[3]++;
                const bool dr = spec && DFT; bool owed = false;       // owed: a pass ran whose tokens the state space blocks have not taken in yet
                while (!(halt || made >= c.n_max || pos + 2 * MAXB + 8 >= CTX)) {
                    if (!dr) {                                        // one token per pass
                        if (feed(&tk, 1, 1) < 0) return -1;
                        CK(cudaMemcpy(hlog.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
                        tk = sample(c, rng); emit(tk); stt[3]++; continue;
                    }
                    // the pending token and drafts for what follows go through in one pass; each position is sampled in turn and
                    // the next draft is kept only when the sample is that draft
                    const int pc[2] = { pos, 0 }; int cc[32];
                    setctl(C_TOK, tk); CK(cudaMemcpy(ctl + C_POS, pc, 8, cudaMemcpyHostToDevice)); if (!owed) setctl(C_NCOMMIT, 0);
                    gmode = 2; wdraft = true; { G& g = graph(0); CK(cudaGraphLaunch(g.ge, sst)); CK(cudaStreamSynchronize(sst)); } owed = false;
                    CK(cudaMemcpy(cc, ctl, sizeof cc, cudaMemcpyDeviceToHost));
                    const int nd = std::max(0, std::min(std::min(MAXB - 1, cc[C_ND]), c.n_max - made - 1));
                    gmode = 1; { G& g = graph(nd); CK(cudaGraphLaunch(g.ge, sst)); CK(cudaStreamSynchronize(sst)); } gmode = 0;
                    if (nd) { stt[4]++; stt[5] += nd; } else stt[3]++;
                    int n = 0;
                    for (int j = 0; j <= nd; j++) {
                        CK(cudaMemcpy(hlog.data(), logits + (size_t)j * V, (size_t)V * 4, cudaMemcpyDeviceToHost));
                        tk = sample(c, rng); emit(tk); n = j;
                        if (halt || made >= c.n_max || j == nd || tk != cc[C_TOK + 1 + j]) break;
                    }
                    stt[6] += n; pos += n + 1; setctl(C_NCOMMIT, n + 1); owed = true;
                }
                if (owed) { commit(); CK(cudaDeviceSynchronize()); }
                gmode = 0;
                return made;
            }
            // greedy: the pick after the last fed token, then passes with the drafter's drafts
            int hs[9]; hs[0] = c.n_stop <= 8 ? c.n_stop : 0; for (int q = 0; q < 8; q++) hs[1 + q] = q < c.n_stop ? c.stop[q] : -1;
            CK(cudaMemcpy(ctl + C_NSTOP, hs, sizeof hs, cudaMemcpyHostToDevice));
            setctl(C_POS, pos - 1); setctl(C_CNT, 0); setctl(C_ND, 0); pick(1);
            const bool dr = spec && DFT && c.n_stop <= 8; wdraft = dr;
            if (dr) ddraft();
            CK(cudaDeviceSynchronize());
            int cc[32], seen = 0; bool ran = false;
            for (;;) {
                CK(cudaMemcpy(cc, ctl, sizeof cc, cudaMemcpyDeviceToHost));
                const int cnt = cc[C_CNT]; pos = cc[C_POS];
                if (ran) stt[6] += cc[C_ACC];
                if (cnt > seen) { tbuf.resize(cnt - seen); CK(cudaMemcpy(tbuf.data(), outtok + seen, (size_t)(cnt - seen) * 4, cudaMemcpyDeviceToHost)); for (int tk : tbuf) emit(tk); seen = cnt; }
                if (halt || made >= c.n_max || pos + 2 * MAXB + 8 >= CTX || cnt >= CAPTOK - 16) break;
                int nd = dr ? std::max(0, std::min(MAXB - 1, cc[C_ND])) : 0; nd = std::max(0, std::min(nd, c.n_max - made - 1));
                if (nd) { stt[4]++; stt[5] += nd; } else stt[3]++;
                G& g = graph(nd);
                CK(cudaGraphLaunch(g.ge, sst)); CK(cudaStreamSynchronize(sst)); ran = true;
            }
            setctl(C_NSTOP, 0);
            return made;
        };
        { size_t f2 = 0, t2 = 0; CK(cudaMemGetInfo(&f2, &t2)); printf("ready: %lld MiB free on the card, context %d\n", (long long)(f2 >> 20), CTX); fflush(stdout); }
        { cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, device)); char buf[1024];
          snprintf(buf, sizeof buf, "{\"device\":%d,\"device_name\":\"%s\",\"ctx\":%d,\"n_vocab\":%d,\"layers\":%d,\"weights_gib\":%.3f,\"load_s\":%.2f,\"pos\":0,\"mtp\":0,\"drafter\":%d,\"input_bits\":%d}",
                   device, pr.name, CTX - 2 * MAXB - 8, V, NL, g_vram / 1073741824.0, std::chrono::duration<double>(hrc::now() - t0).count(), DFT ? 1 : 0, XB);
          std::lock_guard<std::mutex> lk(srv->m); srv->info = buf; srv->ctx = CTX - 2 * MAXB - 8; srv->n_vocab = V; srv->has_dft = DFT ? 1 : 0; srv->ready = true; }
        srv->cv.notify_all();
        for (;;) {
            Cmd* c;
            { std::unique_lock<std::mutex> lk(srv->m); srv->cv.wait(lk, [&] { return srv->busy; }); c = srv->cur; }
            const int op = c->op; c->rc = 0;
            try {
            if (op == OP_RESET) reset();
            else if (op == OP_FEED) c->rc = feed(c->ids, c->n, c->want);
            else if (op == OP_LOGITS) CK(cudaMemcpy(c->fout, logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
            else if (op == OP_GEN) c->rc = generate(*c);
            else if (op == OP_SPEC) spec = c->a != 0;
            else if (op == OP_STATS) { for (int i = 0; i < 8; i++) c->lout[i] = stt[i]; c->lout[7] = stt[5] - stt[6]; }
            else if (op == OP_CKPT) {                                 // the recurrent state; the caches below this position stay in place
                Snap& s = snaps[c->a]; s.pos = pos; s.d.resize((size_t)n_s * (CONVN + STN)); float* w = s.d.data();
                for (int il = 0; il < NL; il++) if (kind[il] == 0) { CK(cudaMemcpy(w, conv[il], CONVN * 4, cudaMemcpyDeviceToHost)); w += CONVN; CK(cudaMemcpy(w, state[il], STN * 4, cudaMemcpyDeviceToHost)); w += STN; }
            } else if (op == OP_RESTORE) {
                Snap& s = snaps[c->a];
                if (s.pos < 0) { g_err = "no checkpoint in that slot"; c->rc = -1; }
                else { const float* w = s.d.data(); for (int il = 0; il < NL; il++) if (kind[il] == 0) { CK(cudaMemcpy(conv[il], w, CONVN * 4, cudaMemcpyHostToDevice)); w += CONVN; CK(cudaMemcpy(state[il], w, STN * 4, cudaMemcpyHostToDevice)); w += STN; } pos = s.pos; }
            }
            } catch (const std::exception& ex) { g_err = ex.what(); c->rc = -1; gmode = 0; }
            { std::lock_guard<std::mutex> lk(srv->m); srv->pos = pos; srv->busy = false; }
            srv->cv.notify_all();
            if (op == OP_CLOSE) break;
        }
        if (cbh) cublasDestroy(cbh);
        return 0;
    }
    if ((int)ids.size() + gen + 2 * MAXB > CTX) { printf("too many tokens for the context of %d\n", CTX); return 1; }
    auto tp = hrc::now();
    prompt(dump != nullptr);
    printf("prompt: %zu tokens in %.3f s (%.1f tok/s), %d per pass\n", ids.size(), std::chrono::duration<double>(hrc::now() - tp).count(), ids.size() / std::chrono::duration<double>(hrc::now() - tp).count(), chunk);
    if (taps) {
        FILE* d = fopen(taps, "wb"); int hd[3] = { (int)ids.size(), (int)tapl.size(), E };
        fwrite(hd, 4, 3, d); fwrite(tapbuf.data(), 4, tapbuf.size(), d); fclose(d);
        printf("taps: %d tokens x %d layers -> %s\n", hd[0], hd[1], taps); taps = nullptr;
    }
    if (DFT && !dtest.empty()) {                                      // block decode at prompt positions: top candidate per slot
        std::vector<float> lgs((size_t)8 * V), hh((size_t)8 * E); bool first = true;
        for (int pp : dtest) {
            if (pp < 1 || pp >= (int)ids.size()) continue;
            int dt[8]; dt[0] = ids[pp]; for (int k = 1; k < 8; k++) dt[k] = DMASK;
            CK(cudaMemcpy(dtok, dt, sizeof dt, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ctl + C_POS, &pp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ctl + C_TOK, dt, 4, cudaMemcpyHostToDevice));
            ddraft(); CK(cudaDeviceSynchronize());
            const auto tb = hrc::now(); for (int r = 0; r < 20; r++) ddraft(); CK(cudaDeviceSynchronize());
            const double ms = std::chrono::duration<double>(hrc::now() - tb).count() / 20 * 1000;
            CK(cudaMemcpy(lgs.data(), dlog, lgs.size() * 4, cudaMemcpyDeviceToHost));
            printf("block at %d: top 1 [", pp);
            for (int s = 1; s < 8; s++) { const float* r = lgs.data() + (size_t)s * V; int b = 0; for (int v = 1; v < V; v++) if (r[v] > r[b]) b = v; printf("%s%d", s > 1 ? ", " : "", b); }
            int cx[32]; CK(cudaMemcpy(cx, ctl, sizeof cx, cudaMemcpyDeviceToHost));
            printf("] | draft ["); for (int s = 0; s < cx[C_ND]; s++) printf("%s%d", s ? ", " : "", cx[C_TOK + 1 + s]);
            printf("] | %.2f ms per draft call\n", ms);
            if (dhdump && first) { CK(cudaMemcpy(hh.data(), dh, hh.size() * 4, cudaMemcpyDeviceToHost)); FILE* d = fopen(dhdump, "wb"); fwrite(hh.data(), 4, hh.size(), d); fclose(d); first = false; }
        }
    }
    if (dftdump && DFT) {                                             // g, then keys and values of each drafter block, for the prompt positions
        const int N = (int)ids.size(); std::vector<float> b((size_t)N * E);
        FILE* d = fopen(dftdump, "wb"); fwrite(&N, 4, 1, d);
        CK(cudaMemcpy(b.data(), gall, (size_t)N * E * 4, cudaMemcpyDeviceToHost)); fwrite(b.data(), 4, (size_t)N * E, d);
        std::vector<uint16_t> hb((size_t)N * DKD);
        for (int il = 0; il < DNL; il++) for (float* src : {dK[il], dV[il]}) { CK(cudaMemcpy(hb.data(), src, hb.size() * 2, cudaMemcpyDeviceToHost)); for (size_t q = 0; q < hb.size(); q++) b[q] = h2f_host(hb[q]); fwrite(b.data(), 4, hb.size(), d); }
        fclose(d); printf("drafter dump: %d positions -> %s\n", N, dftdump);
    }
    if (dump) {
        CK(cudaMemcpy(hl.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
        FILE* d = fopen(dump, "wb"); fwrite(dumpv.data(), 4, dumpv.size(), d); fwrite(hl.data(), 4, hl.size(), d); fclose(d);
        printf("dump: %zu block outputs and %d logits -> %s\n", dumpv.size() / E, V, dump);
    }
    if (getenv("NEMO_PROF")) {
        for (int B : {8, 16, 32}) {
            setctl(C_POS, (int)ids.size());
            for (int r = 0; r < 6; r++) { if (r == 1) { CK(cudaDeviceSynchronize()); g_pt.clear(); g_prof = 1; g_pl = hrc::now(); } step(B, 1, false); }
            g_prof = 0; double tot = 0; for (auto& kv : g_pt) tot += kv.second;
            printf("profile, %d tokens per pass: %.2f ms\n", B, tot / 5 * 1000);
            for (auto& kv : g_pt) printf("  %-22s %7.3f ms\n", kv.first.c_str(), kv.second / 5 * 1000);
        }
        return 0;
    }
    if (gen < 2) return 0;
    // plain decoding: one token per pass
    first_pick();
    { G& g = graph(0);
      CK(cudaGraphLaunch(g.ge, sst)); CK(cudaStreamSynchronize(sst));            // the first launch also warms up
      const auto tg = hrc::now();
      for (int s = 2; s < gen; s++) CK(cudaGraphLaunch(g.ge, sst));
      CK(cudaStreamSynchronize(sst));
      const double dt = std::chrono::duration<double>(hrc::now() - tg).count();
      if (gen > 2) printf("decode: %d tokens in %.3f s (%.1f tok/s, %.2f ms per token), one token per pass\n", gen - 2, dt, (gen - 2) / dt, dt / (gen - 2) * 1000); }
    std::vector<int> truth(gen); CK(cudaMemcpy(truth.data(), outtok, (size_t)gen * 4, cudaMemcpyDeviceToHost));
    printf("out:"); for (int i = 0; i < gen; i++) printf("%s%d", i ? "," : " ", truth[i]); printf("\n");
    // what a pass with nd drafts costs when every draft is right: the drafts are the tokens the plain run produced
    for (int nd : oracle) {
        prompt(false); first_pick();
        G& g = graph(nd);
        int cc[32], cycles = 0; double dt = 0;
        for (int rep = 0; rep < 2; rep++) {                           // the first round warms the graph up, the second is timed
            if (rep) { prompt(false); first_pick(); }
            const auto tg = hrc::now(); cycles = 0;
            for (;;) {
                CK(cudaMemcpy(cc, ctl, sizeof cc, cudaMemcpyDeviceToHost));
                const int cnt = cc[C_CNT]; if (cnt >= gen) break;
                int dr[MAXB]; for (int k = 0; k < nd; k++) dr[k] = cnt + k < gen ? truth[cnt + k] : 0;
                if (nd) CK(cudaMemcpy(ctl + C_TOK + 1, dr, (size_t)nd * 4, cudaMemcpyHostToDevice));
                CK(cudaGraphLaunch(g.ge, sst)); CK(cudaStreamSynchronize(sst)); cycles++;
            }
            dt = std::chrono::duration<double>(hrc::now() - tg).count();
        }
        std::vector<int> got(gen); CK(cudaMemcpy(got.data(), outtok, (size_t)gen * 4, cudaMemcpyDeviceToHost));
        int same = 0; while (same < gen && got[same] == truth[same]) same++;
        printf("%d right drafts per pass: %d tokens in %d passes, %.3f s (%.1f tok/s, %.2f ms per pass); %s\n", nd, gen - 1, cycles, dt, (gen - 1) / dt, dt / cycles * 1000,
               same == gen ? "same tokens as plain decoding" : "TOKENS DIFFER from plain decoding");
        if (same != gen) printf("  first difference at token %d: %d against %d\n", same, got[same], truth[same]);
    }
    if (DFT && realrun) {                                              // the loop with the drafter's own drafts
        wdraft = true; int cc[32], cycles = 0, drafted = 0; double dtm = 0;
        for (int rep = 0; rep < 2; rep++) {                           // the first round records the graphs, the second is timed
            prompt(false); first_pick(); ddraft(); CK(cudaDeviceSynchronize());
            const auto tg = hrc::now(); cycles = 0; drafted = 0;
            for (;;) {
                CK(cudaMemcpy(cc, ctl, sizeof cc, cudaMemcpyDeviceToHost));
                if (cc[C_CNT] >= gen) break;
                const int nd = std::max(0, std::min(MAXB - 1, cc[C_ND])); drafted += nd;
                G& g = graph(nd);
                CK(cudaGraphLaunch(g.ge, sst)); CK(cudaStreamSynchronize(sst)); cycles++;
            }
            dtm = std::chrono::duration<double>(hrc::now() - tg).count();
        }
        std::vector<int> got(gen); CK(cudaMemcpy(got.data(), outtok, (size_t)gen * 4, cudaMemcpyDeviceToHost));
        int same = 0; while (same < gen && got[same] == truth[same]) same++;
        printf("real drafts (p_min %.2f, up to %d per call): %d tokens in %d passes, %.3f s (%.1f tok/s, %.2f ms per pass); drafted %d, kept %d (%.0f%%); %s\n", PMIN, DMAX, gen - 1, cycles, dtm, (gen - 1) / dtm,
               dtm / cycles * 1000, drafted, cc[C_ACCSUM], drafted ? 100.0 * cc[C_ACCSUM] / drafted : 0.0, same == gen ? "same tokens as plain decoding" : "TOKENS DIFFER from plain decoding");
    }
    return 0;
}

#ifndef NEMO_DLL
int main(int argc, char** argv) { return engine_main(argc, argv, nullptr); }
#else
SPW_API const char* spw_last_error() { return g_err.c_str(); }
// path: the tensor manifest (tools/g4_manifest.py). SPW_NEMO_DRAFT: manifest of the drafter file, if any. SPW_NEMO_PMIN: draft threshold.
static std::mutex g_one; static bool g_live = false;                  // the engine keeps its state in this library: one model per process
SPW_API void* spw_open(const char* path, int ctx, int device) {
    { std::lock_guard<std::mutex> lk(g_one); if (g_live) { g_err = "this library runs one model per process; close the one that is open first"; return nullptr; } g_live = true; }
    g_err.clear();
    Server* s = new Server();
    s->args = {"nemo", path, "--device", std::to_string(device), "--ctx", std::to_string(ctx)};
    if (const char* d = getenv("SPW_NEMO_DRAFT")) if (*d) { s->args.push_back("--dft"); s->args.push_back(d); }
    if (const char* d = getenv("SPW_NEMO_PMIN")) if (*d) { s->args.push_back("--pmin"); s->args.push_back(d); }
    s->th = std::thread([s]() {
        std::vector<char*> av; for (auto& a : s->args) av.push_back(&a[0]);
        int rc = 1;
        try { rc = engine_main((int)av.size(), av.data(), s); } catch (const std::exception& ex) { g_err = ex.what(); }
        cudaDeviceReset();                                                // everything this engine held on the card
        if (rc != 0 || !s->ready) { std::lock_guard<std::mutex> lk(s->m); s->failed = true; }
        s->cv.notify_all();
    });
    { std::unique_lock<std::mutex> lk(s->m); s->cv.wait(lk, [&] { return s->ready || s->failed; }); }
    if (s->failed) { s->th.join(); delete s; { std::lock_guard<std::mutex> lk(g_one); g_live = false; } if (g_err.empty()) g_err = "the Nemotron engine did not start (its messages are on the console)"; return nullptr; }
    return s;
}
SPW_API int spw_info(void* h, char* buf, int n) { Server* s = (Server*)h; return snprintf(buf, n, "%s", s->info.c_str()); }
SPW_API int spw_pos(void* h) { return ((Server*)h)->pos; }
SPW_API int spw_reset(void* h) { Cmd c; c.op = OP_RESET; return call((Server*)h, c); }
SPW_API int spw_feed(void* h, const int* ids, int n, int want_logits) { Cmd c; c.op = OP_FEED; c.ids = ids; c.n = n; c.want = want_logits; return call((Server*)h, c); }
SPW_API int spw_logits(void* h, float* out) { Cmd c; c.op = OP_LOGITS; c.fout = out; return call((Server*)h, c); }
SPW_API int spw_topk(void* h, float* vals, int* ids, int k) {
    Server* s = (Server*)h; std::vector<float> lg(s->n_vocab); Cmd c; c.op = OP_LOGITS; c.fout = lg.data(); if (call(s, c) < 0) return -1;
    std::vector<int> o(s->n_vocab); std::iota(o.begin(), o.end(), 0); k = std::min(k, s->n_vocab);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int x, int y) { return lg[x] > lg[y] || (lg[x] == lg[y] && x < y); });
    for (int i = 0; i < k; i++) { vals[i] = lg[o[i]]; ids[i] = o[i]; }
    return k;
}
SPW_API int spw_generate(void* h, int n_max, float temp, int top_k, float top_p, float min_p, unsigned long long seed, const int* stop, int n_stop, int* out, int (*cb)(int, void*), void* user) {
    Cmd c; c.op = OP_GEN; c.n_max = n_max; c.temp = temp; c.top_k = top_k; c.top_p = top_p; c.min_p = min_p; c.seed = seed; c.stop = stop; c.n_stop = n_stop; c.out = out; c.cb = cb; c.user = user;
    return call((Server*)h, c);
}
SPW_API int spw_checkpoint(void* h, int slot) { if (slot < 0 || slot >= 4) { g_err = "bad slot"; return -1; } Cmd c; c.op = OP_CKPT; c.a = slot; return call((Server*)h, c); }
SPW_API int spw_restore(void* h, int slot) { if (slot < 0 || slot >= 4) { g_err = "bad slot"; return -1; } Cmd c; c.op = OP_RESTORE; c.a = slot; return call((Server*)h, c); }
SPW_API void spw_set_batch(void*, int) {}
SPW_API void spw_set_spec(void* h, int mode, int) { Cmd c; c.op = OP_SPEC; c.a = mode; call((Server*)h, c); }
SPW_API void spw_spec_stats(void* h, long long* v) { Cmd c; c.op = OP_STATS; c.lout = v; call((Server*)h, c); }
SPW_API int spw_has_mtp(void* h) { return ((Server*)h)->has_dft; }
SPW_API int spw_store_add(void*, const int*, int) { return 0; }
SPW_API void spw_store_clear(void*) {}
SPW_API void spw_store_stats(void*, long long* v, int) { for (int i = 0; i < 4; i++) v[i] = 0; }
SPW_API void spw_close(void* h) { Server* s = (Server*)h; Cmd c; c.op = OP_CLOSE; call(s, c); s->th.join(); delete s; std::lock_guard<std::mutex> lk(g_one); g_live = false; }
#endif
