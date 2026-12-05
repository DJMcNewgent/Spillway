// Spillway native engine. A CUDA decoder for qwen35moe GGUF files (Qwen3.5 / 3.6 MoE family).
// Computes straight from the GGUF's quantized blocks (Q4_K, Q6_K, F32), keeps every per-token step on the GPU,
// and replays one CUDA graph per token. Exposes a small C API (spw_*) used by the Python front end.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#ifdef _WIN32
#define SPW_API extern "C" __declspec(dllexport)
#define fseek64 _fseeki64
#else
#define SPW_API extern "C" __attribute__((visibility("default")))
#define fseek64 fseeko
#endif

enum { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4K = 12, T_Q5K = 13, T_Q6K = 14, T_Q8R = 100 };
static const int TOPK = 64;

static std::string g_err;
#define FAIL(...) do { char b_[512]; snprintf(b_, sizeof b_, __VA_ARGS__); g_err = b_; return false; } while (0)
#define CKB(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) FAIL("CUDA error %s at line %d", cudaGetErrorString(e_), __LINE__); } while (0)
#define CKI(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { char b_[256]; snprintf(b_, sizeof b_, "CUDA error %s at line %d", cudaGetErrorString(e_), __LINE__); g_err = b_; return -1; } } while (0)

// ================================================================== device helpers
__device__ __forceinline__ float h2f(const uint8_t* p) {
    unsigned short u = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_allsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float block256_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    __syncthreads();
    return t;
}
// v2 decode: RMS norm scale from 64 per-block partial sums of x^2 (fixed order, every lane gets it)
__device__ __forceinline__ float norm_scale(const float* ssp, float eps, int lane) {
    return rsqrtf(warp_allsum(ssp[lane] + ssp[lane + 32]) / 2048.f + eps);
}
__device__ __forceinline__ void q4k_sm(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// One lane's share of dot(Q4_K block, x). sx holds sums of x over 32-wide sub-blocks. Blocks are 16-byte aligned.
__device__ __forceinline__ float q4k_lane(const uint8_t* blk, int lane, const float* x, const float* sx) {
    uint32_t w = __ldg((const uint32_t*)(blk + 16 + 4 * lane));
    uint32_t dm = __ldg((const uint32_t*)blk);
    int c = lane >> 3, l0 = (lane & 7) * 4;
    float4 a = *(const float4*)(x + c * 64 + l0);
    float4 b = *(const float4*)(x + c * 64 + 32 + l0);
    float sl = (float)(w & 15u) * a.x + (float)((w >> 8) & 15u) * a.y + (float)((w >> 16) & 15u) * a.z + (float)((w >> 24) & 15u) * a.w;
    float sh = (float)((w >> 4) & 15u) * b.x + (float)((w >> 12) & 15u) * b.y + (float)((w >> 20) & 15u) * b.z + (float)(w >> 28) * b.w;
    int sc0, m0, sc1, m1;
    q4k_sm(blk + 4, 2 * c, sc0, m0);
    q4k_sm(blk + 4, 2 * c + 1, sc1, m1);
    float d = __half2float(__ushort_as_half((unsigned short)(dm & 0xFFFFu)));
    float p = d * ((float)sc0 * sl + (float)sc1 * sh);
    if ((lane & 7) == 0) {
        float dmin = __half2float(__ushort_as_half((unsigned short)(dm >> 16)));
        p -= dmin * ((float)m0 * sx[2 * c] + (float)m1 * sx[2 * c + 1]);
    }
    return p;
}
__device__ __forceinline__ float q6k_unit(const uint8_t* blk, int hf, int l, const float* x) {
    const uint8_t* ql = blk + hf * 64;
    const uint8_t* qh = blk + 128 + hf * 32;
    const int8_t* sc = (const int8_t*)(blk + 192 + hf * 8);
    int a = ql[l], b = ql[l + 32], hh = qh[l], is = l >> 4;
    int q1 = ((a & 0xF) | (((hh >> 0) & 3) << 4)) - 32;
    int q2 = ((b & 0xF) | (((hh >> 2) & 3) << 4)) - 32;
    int q3 = ((a >> 4) | (((hh >> 4) & 3) << 4)) - 32;
    int q4 = ((b >> 4) | (((hh >> 6) & 3) << 4)) - 32;
    const float* xx = x + hf * 128 + l;
    return (float)(sc[is] * q1) * xx[0] + (float)(sc[is + 2] * q2) * xx[32]
         + (float)(sc[is + 4] * q3) * xx[64] + (float)(sc[is + 6] * q4) * xx[96];
}
__device__ __forceinline__ float q6k_lane(const uint8_t* blk, int lane, const float* x) {
    return h2f(blk + 208) * (q6k_unit(blk, 0, lane, x) + q6k_unit(blk, 1, lane, x));
}
// Q8R: a Q8_0 row rearranged at load time into [K int8 weights][K/32 fp16 scales], so every load is aligned.
// dot of weights [o, o+8) of the row with x[o .. o+8).
__device__ __forceinline__ float q8r_dot8(const uint8_t* row, int K, int o, const float* x) {
    uint2 w = __ldg((const uint2*)(row + o));
    float sc = __half2float(__ushort_as_half(__ldg((const unsigned short*)(row + K + (o >> 5) * 2))));
    float4 a = *(const float4*)(x + o), b = *(const float4*)(x + o + 4);
    float s = (float)(int8_t)(w.x) * a.x + (float)(int8_t)(w.x >> 8) * a.y + (float)(int8_t)(w.x >> 16) * a.z + (float)(int8_t)(w.x >> 24) * a.w
            + (float)(int8_t)(w.y) * b.x + (float)(int8_t)(w.y >> 8) * b.y + (float)(int8_t)(w.y >> 16) * b.z + (float)(int8_t)(w.y >> 24) * b.w;
    return sc * s;
}
// One warp: dot(row, x) over NB blocks of 256, fully unrolled so all loads are in flight together. Valid in every lane.
template <int NB>
__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ W, int ty, int row, const float* __restrict__ x,
                                         const float* __restrict__ sx, int lane) {
    float acc = 0.f;
    if (ty == T_Q4K) {
        const uint8_t* rp = W + (size_t)row * NB * 144;
#pragma unroll
        for (int b = 0; b < NB; ++b) acc += q4k_lane(rp + b * 144, lane, x + b * 256, sx + b * 8);
    } else if (ty == T_Q6K) {
        const uint8_t* rp = W + (size_t)row * NB * 210;
#pragma unroll
        for (int b = 0; b < NB; ++b) acc += q6k_lane(rp + b * 210, lane, x + b * 256);
    } else if (ty == T_Q8R) {
        const uint8_t* rp = W + (size_t)row * NB * 272;
#pragma unroll
        for (int b = 0; b < NB; ++b) acc += q8r_dot8(rp, NB * 256, b * 256 + lane * 8, x);
    } else {
        const float4* rp = (const float4*)((const float*)W + (size_t)row * NB * 256);
        const float4* x4 = (const float4*)x;
#pragma unroll
        for (int i = 0; i < NB * 2; ++i) {
            float4 w = __ldg(rp + i * 32 + lane), v = x4[i * 32 + lane];
            acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
        }
    }
    return warp_allsum(acc);
}

// ---------------------------------------------------------------- "last block" tails
// A kernel that produces the residual stream finishes with its last block normalizing it for the next consumer,
// so no separate norm launch is needed. The counter is reset by the last block, so one counter serves every kernel.
__device__ __forceinline__ bool last_block(unsigned* counter) {
    __shared__ bool am_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned t = atomicAdd(counter, 1u);
        am_last = (t == gridDim.x * gridDim.y - 1);
        if (am_last) *counter = 0;
    }
    __syncthreads();
    return am_last;
}
// 256 threads: thread t holds v[0..8) = x[t*8 .. t*8+8). Optionally stores x to y. xn = rmsnorm(x) * nw;
// sx = 32-wide sums of xn; wts[8] = sigmoid(gsh . xn) if gsh; pos += 1 if pos.
__device__ void tail_norm_v(float* v, float* y, const float* nw, const float* gsh, float* xn, float* sx, float* wts, float eps, int* pos) {
    __shared__ float red[8], red2[8];
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { ss += v[i] * v[i]; if (y) y[t * 8 + i] = v[i]; }
    ss = warp_sum(ss);
    if (lane == 0) red[w] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    float sc = rsqrtf(tot / 2048.f + eps), s8 = 0.f, g = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float yy = v[i] * sc * nw[t * 8 + i];
        xn[t * 8 + i] = yy;
        s8 += yy;
        if (gsh) g += gsh[t * 8 + i] * yy;
    }
    s8 += __shfl_down_sync(0xffffffffu, s8, 1);
    s8 += __shfl_down_sync(0xffffffffu, s8, 2);
    if ((t & 3) == 0) sx[t >> 2] = s8;
    if (gsh) {
        g = warp_sum(g);
        if (lane == 0) red2[w] = g;
        __syncthreads();
        if (t == 0) { float s = 0.f; for (int i = 0; i < 8; ++i) s += red2[i]; wts[8] = sigm(s); }
    }
    if (pos && t == 0) *pos += 1;
}
__device__ void tail_norm(const float* x, const float* nw, const float* gsh, float* xn, float* sx, float* wts, float eps, int* pos) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __ldcg(x + threadIdx.x * 8 + i);
    tail_norm_v(v, nullptr, nw, gsh, xn, sx, wts, eps, pos);
}
// Sum of KS partial vectors (each 2048 long, stride 2048) plus the residual, for this thread's 8 rows.
template <int KS>
__device__ __forceinline__ void sum_parts(const float* part, const float* add, float* v) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = threadIdx.x * 8 + i;
        float a = add[r];
#pragma unroll
        for (int g = 0; g < KS; ++g) a += __ldcg(part + g * 2048 + r);
        v[i] = a;
    }
}
struct Tail { const float* nw; const float* gsh; float* xn; float* sx; float* wts; int* pos; unsigned* counter; float eps; };

// ================================================================== matrix x vector (one warp per row, 8 rows per block)
// Up to four matrices sharing one input. Matrix 0 may add a residual, feed the gated delta net's conv1d (+SiLU, state
// shifted in place), and end with a tail norm of its output.
struct MV {
    const uint8_t* W[4]; int ty[4]; int rows[4]; float* y[4]; int n;
    const float* add;
    const float* conv_w; float* conv_s; float* conv_out;
    Tail tail;
    const float* ssp; float eps;      // v2: scale results by the norm scale from these partials
};
template <int NB>
__global__ void __launch_bounds__(256) k_mv(MV m, const float* __restrict__ x, const float* __restrict__ sx) {
    int lane = threadIdx.x & 31, nw = gridDim.x * 8, R = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) if (i < m.n) R += m.rows[i];
    const float nsc = m.ssp ? norm_scale(m.ssp, m.eps, lane) : 1.f;
    for (int r0 = blockIdx.x * 8 + (threadIdx.x >> 5); r0 < R; r0 += nw) {
        int r = r0, k = -1;
#pragma unroll
        for (int i = 0; i < 4; ++i) if (k < 0 && i < m.n) { if (r < m.rows[i]) k = i; else r -= m.rows[i]; }
        const uint8_t* Wk = m.W[0]; int tk = m.ty[0]; float* yk = m.y[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) if (k == i) { Wk = m.W[i]; tk = m.ty[i]; yk = m.y[i]; }
        float acc = row_dot<NB>(Wk, tk, r, x, sx, lane);
        acc *= nsc;
        if (lane == 0) {
            if (k == 0 && m.add) acc += m.add[r];
            yk[r] = acc;
            if (k == 0 && m.conv_w) {
                float* s = m.conv_s + (size_t)r * 3;
                const float* w = m.conv_w + (size_t)r * 4;
                float o = s[0] * w[0] + s[1] * w[1] + s[2] * w[2] + acc * w[3];
                s[0] = s[1]; s[1] = s[2]; s[2] = acc;
                m.conv_out[r] = o * sigm(o);
            }
        }
    }
    if (m.tail.nw && last_block(m.tail.counter))
        tail_norm(m.y[0], m.tail.nw, m.tail.gsh, m.tail.xn, m.tail.sx, m.tail.wts, m.tail.eps, m.tail.pos);
}

// Token embedding: dequantize row toks[*pos]; the last block normalizes it for layer 0.
__global__ void __launch_bounds__(256) k_embed(const uint8_t* E, int ty, const int* toks, const int* pos, float* x, int ne, Tail tl) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ne) {
        int t = toks[*pos], nb = ne >> 8, j = i & 255;
        if (ty == T_Q4K) {
            const uint8_t* blk = E + ((size_t)t * nb + (i >> 8)) * 144;
            int c = j >> 6, l = j & 63;
            uint8_t q = blk[16 + c * 32 + (l & 31)];
            int v = l < 32 ? (q & 15) : (q >> 4), sc, m;
            q4k_sm(blk + 4, 2 * c + (l >= 32), sc, m);
            x[i] = h2f(blk) * (float)(sc * v) - h2f(blk + 2) * (float)m;
        } else if (ty == T_Q6K) {
            const uint8_t* blk = E + ((size_t)t * nb + (i >> 8)) * 210;
            int hf = j >> 7, l = j & 127, qd = l >> 5, ll = l & 31;
            const uint8_t* ql = blk + hf * 64;
            const uint8_t* qh = blk + 128 + hf * 32;
            const int8_t* sc = (const int8_t*)(blk + 192 + hf * 8);
            int a = (qd & 1) ? ql[ll + 32] : ql[ll];
            int nib = qd >= 2 ? (a >> 4) : (a & 15);
            int q = (nib | (((qh[ll] >> (2 * qd)) & 3) << 4)) - 32;
            x[i] = h2f(blk + 208) * (float)(sc[(ll >> 4) + 2 * qd] * q);
        } else {
            x[i] = ((const float*)E)[(size_t)t * ne + i];
        }
    }
    if (last_block(tl.counter)) tail_norm(x, tl.nw, nullptr, tl.xn, tl.sx, tl.wts, tl.eps, nullptr);
}

// ================================================================== MoE
// Router: 256 F32 rows (one warp each, 32 blocks). The last block picks the top 8 and their softmax weights.
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ Wr, const float* __restrict__ xn, float* rl,
                                                int* sel, float* wts, unsigned* counter) {
    __shared__ float l[256];
    __shared__ float sv[8];
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    float acc = row_dot<8>((const uint8_t*)Wr, T_F32, row, xn, nullptr, lane);
    if (lane == 0) rl[row] = acc;
    if (!last_block(counter)) return;
    int t = threadIdx.x;
    l[t] = __ldcg(rl + t);
    __syncthreads();
    float me = l[t];
    int rank = 0;
    for (int j = 0; j < 256; ++j) { float o = l[j]; rank += (o > me) || (o == me && j < t); }
    if (rank < 8) { sel[rank] = t; sv[rank] = me; }
    __syncthreads();
    if (t == 0) {
        float e[8], s = 0.f;
        for (int r = 0; r < 8; ++r) { e[r] = expf(sv[r] - sv[0]); s += e[r]; }
        for (int r = 0; r < 8; ++r) wts[r] = e[r] / s;
    }
}
// gate and up projections of the 8 routed experts and the shared expert; h = w_e * SiLU(g) * u.
__global__ void __launch_bounds__(256) k_gate_up(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                 const uint8_t* __restrict__ Wgs, const uint8_t* __restrict__ Wus,
                                                 const int* sel, const float* wts, const float* __restrict__ x,
                                                 const float* __restrict__ sx, float* h) {
    const int NFF = 512, NB = 8;
    int lane = threadIdx.x & 31, nw = gridDim.x * 8;
    const size_t rowb = (size_t)NB * 144;
    for (int R = blockIdx.x * 8 + (threadIdx.x >> 5); R < 9 * NFF; R += nw) {
        int e = R / NFF, r = R % NFF;
        size_t off = (size_t)r * rowb;
        const uint8_t* pg; const uint8_t* pu;
        if (e < 8) { size_t eo = (size_t)sel[e] * NFF * rowb; pg = Wg + eo + off; pu = Wu + eo + off; }
        else { pg = Wgs + off; pu = Wus + off; }
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            g += q4k_lane(pg + b * 144, lane, x + b * 256, sx + b * 8);
            u += q4k_lane(pu + b * 144, lane, x + b * 256, sx + b * 8);
        }
        g = warp_sum(g); u = warp_sum(u);
        if (lane == 0) h[R] = wts[e] * (g * sigm(g)) * u;
    }
}
// down projection of all 9 experts summed, plus the residual; tail normalizes the result for the next layer.
template <int TY>
__global__ void __launch_bounds__(256) k_down(const uint8_t* __restrict__ Wd, const uint8_t* __restrict__ Wds, const int* sel,
                                              const float* __restrict__ h, float* y, const float* add, Tail tl) {
    const int ROWS = 2048, NFF = 512, NB = 2, BS = TY == T_Q6K ? 210 : 144;
    __shared__ float shs[9 * 16];
    if (TY == T_Q4K) {
        if (threadIdx.x < 9 * 16) {
            const float4* h4 = (const float4*)(h + threadIdx.x * 32);
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { float4 v = h4[k]; s += v.x + v.y + v.z + v.w; }
            shs[threadIdx.x] = s;
        }
        __syncthreads();
    }
    int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t rowb = (size_t)NB * BS;
    int se[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) se[e] = sel[e];
    float acc = 0.f;
#pragma unroll
    for (int e = 0; e < 9; ++e) {
        const uint8_t* rp = (e < 8 ? Wd + (size_t)se[e] * ROWS * rowb : Wds) + (size_t)row * rowb;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (TY == T_Q6K) acc += q6k_lane(rp + b * BS, lane, h + e * NFF + b * 256);
            else acc += q4k_lane(rp + b * BS, lane, h + e * NFF + b * 256, shs + e * 16 + b * 8);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc + add[row];
    if (last_block(tl.counter)) tail_norm(y, tl.nw, tl.gsh, tl.xn, tl.sx, tl.wts, tl.eps, tl.pos);
}

// ---------------------------------------------------------------- split-K kernels for the small per-layer matrices
// One warp per (row, slice); slices write partials; the last block adds the slices and the residual in a fixed order
// (deterministic) and runs the tail norm for the next consumer.
template <int NBP>
__device__ __forceinline__ float seg_dot(const uint8_t* rp, int ty, const float* x, const float* sx, int lane) {
    float acc = 0.f;
    if (ty == T_Q4K) {
#pragma unroll
        for (int b = 0; b < NBP; ++b) acc += q4k_lane(rp + b * 144, lane, x + b * 256, sx + b * 8);
    } else {
#pragma unroll
        for (int b = 0; b < NBP; ++b) acc += q6k_lane(rp + b * 210, lane, x + b * 256);
    }
    return warp_allsum(acc);
}
// output projection 4096 -> 2048 (+ residual), K split in KS slices (gridDim.y)
template <int KS>
__global__ void __launch_bounds__(256) k_oproj(const uint8_t* __restrict__ W, int ty, const float* __restrict__ x,
                                               const float* __restrict__ sx, float* part, float* y, const float* add, Tail tl) {
    const int NBP = 16 / KS;
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), g = blockIdx.y;
    const int bs = ty == T_Q4K ? 144 : 210;
    const uint8_t* rp = W + ((size_t)row * 16 + g * NBP) * bs;
    float acc = seg_dot<NBP>(rp, ty, x + g * NBP * 256, sx + g * NBP * 8, lane);
    if (lane == 0) part[g * 2048 + row] = acc;
    if (last_block(tl.counter)) {
        float v[8];
        sum_parts<KS>(part, add, v);
        tail_norm_v(v, y, tl.nw, tl.gsh, tl.xn, tl.sx, tl.wts, tl.eps, tl.pos);
    }
}
// router: 256 F32 rows x 2048, K split in 4 slices; the last block sums slices and picks the top 8
__global__ void __launch_bounds__(256) k_router4(const float* __restrict__ Wr, const float* __restrict__ xn, float* rp4,
                                                 int* sel, float* wts, unsigned* counter) {
    __shared__ float l[256];
    __shared__ float sv[8];
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), g = blockIdx.y;
    const float4* w4 = (const float4*)(Wr + (size_t)row * 2048 + g * 512);
    const float4* x4 = (const float4*)(xn + g * 512);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { float4 w = __ldg(w4 + i * 32 + lane), v = x4[i * 32 + lane]; acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w; }
    acc = warp_allsum(acc);
    if (lane == 0) rp4[g * 256 + row] = acc;
    if (!last_block(counter)) return;
    int t = threadIdx.x;
    l[t] = __ldcg(rp4 + t) + __ldcg(rp4 + 256 + t) + __ldcg(rp4 + 512 + t) + __ldcg(rp4 + 768 + t);
    __syncthreads();
    float me = l[t];
    int rank = 0;
    for (int j = 0; j < 256; ++j) { float o = l[j]; rank += (o > me) || (o == me && j < t); }
    if (rank < 8) { sel[rank] = t; sv[rank] = me; }
    __syncthreads();
    if (t == 0) {
        float e[8], s = 0.f;
        for (int r = 0; r < 8; ++r) { e[r] = expf(sv[r] - sv[0]); s += e[r]; }
        for (int r = 0; r < 8; ++r) wts[r] = e[r] / s;
    }
}
// expert down projections: blockIdx.y = group of 3 experts (group 2 includes the shared expert)
template <int TY>
__global__ void __launch_bounds__(256) k_down3(const uint8_t* __restrict__ Wd, const uint8_t* __restrict__ Wds, const int* sel,
                                               const float* __restrict__ h, float* part, float* y, const float* add, Tail tl) {
    const int ROWS = 2048, NFF = 512, NB = 2, BS = TY == T_Q6K ? 210 : 144;
    __shared__ float shs[3 * 16];
    int g = blockIdx.y;
    if (TY == T_Q4K) {
        if (threadIdx.x < 3 * 16) {
            const float4* h4 = (const float4*)(h + (g * 3) * NFF + threadIdx.x * 32);
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { float4 v = h4[k]; s += v.x + v.y + v.z + v.w; }
            shs[threadIdx.x] = s;
        }
        __syncthreads();
    }
    int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t rowb = (size_t)NB * BS;
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int e = g * 3 + k;
        const uint8_t* rp = (e < 8 ? Wd + (size_t)sel[e] * ROWS * rowb : Wds) + (size_t)row * rowb;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (TY == T_Q6K) acc += q6k_lane(rp + b * BS, lane, h + e * NFF + b * 256);
            else acc += q4k_lane(rp + b * BS, lane, h + e * NFF + b * 256, shs + k * 16 + b * 8);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) part[g * 2048 + row] = acc;
    if (last_block(tl.counter)) {
        float v[8];
        sum_parts<3>(part, add, v);
        tail_norm_v(v, y, tl.nw, tl.gsh, tl.xn, tl.sx, tl.wts, tl.eps, tl.pos);
    }
}

// ---------------------------------------------------------------- tail-free norm handoff (decode path v2)
// RMS norm is a per-vector scalar, so it factors out of every dot product: dot(W, rms(x)*w) = scale * dot(W, x*w) with
// scale = rsqrt(mean(x^2) + eps). Producers write u = x*w, the 32-wide sums of u, and per-block partial sums of x^2
// (one block = 32 complete rows, 64 blocks). Consumers reduce the 64 partials in a fixed order and scale their results.
// No kernel needs a serial "last block" phase any more.
struct Prod { float* y; float* u; float* sxr; float* ssp; float* gp; const float* nw; const float* gsh; int* pos; };
__device__ __forceinline__ void prod_rows32(const Prod& P, int blk, float yy, int lane) {   // called by one full warp; lane = row
    int r = blk * 32 + lane;
    float uu = yy * P.nw[r];
    P.y[r] = yy; P.u[r] = uu;
    float ss = warp_allsum(yy * yy), su = warp_allsum(uu);
    float sg = P.gsh ? warp_allsum(P.gsh[r] * uu) : 0.f;
    if (lane == 0) { P.ssp[blk] = ss; P.sxr[blk] = su; if (P.gsh) P.gp[blk] = sg; if (P.pos && blk == 0) *P.pos += 1; }
}
// 64 blocks x 32 threads
__global__ void k_embed2(const uint8_t* E, int ty, const int* toks, const int* pos, Prod P) {
    int lane = threadIdx.x, i = blockIdx.x * 32 + lane, t = toks[*pos], j = i & 255;
    float v;
    if (ty == T_Q4K) {
        const uint8_t* blk = E + ((size_t)t * 8 + (i >> 8)) * 144;
        int c = j >> 6, l = j & 63;
        uint8_t q = blk[16 + c * 32 + (l & 31)];
        int vv = l < 32 ? (q & 15) : (q >> 4), sc, m;
        q4k_sm(blk + 4, 2 * c + (l >= 32), sc, m);
        v = h2f(blk) * (float)(sc * vv) - h2f(blk + 2) * (float)m;
    } else if (ty == T_Q6K) {
        const uint8_t* blk = E + ((size_t)t * 8 + (i >> 8)) * 210;
        int hf = j >> 7, l = j & 127, qd = l >> 5, ll = l & 31;
        const uint8_t* ql = blk + hf * 64;
        const uint8_t* qh = blk + 128 + hf * 32;
        const int8_t* sc = (const int8_t*)(blk + 192 + hf * 8);
        int a = (qd & 1) ? ql[ll + 32] : ql[ll];
        int nib = qd >= 2 ? (a >> 4) : (a & 15);
        int q = (nib | (((qh[ll] >> (2 * qd)) & 3) << 4)) - 32;
        v = h2f(blk + 208) * (float)(sc[(ll >> 4) + 2 * qd] * q);
    } else if (ty == T_Q8R) {
        const uint8_t* row = E + (size_t)t * 2176;
        v = h2f(row + 2048 + (i >> 5) * 2) * (float)(int8_t)row[i];
    } else v = ((const float*)E)[(size_t)t * 2048 + i];
    prod_rows32(P, blockIdx.x, v, lane);
}
// output projection 4096 -> 2048 + residual. 64 blocks x 1024 threads, one warp per row.
__global__ void __launch_bounds__(1024) k_oproj2(const uint8_t* __restrict__ W, int ty, const float* __restrict__ x,
                                                 const float* __restrict__ sx, const float* add, Prod P) {
    __shared__ float sy[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, row = blockIdx.x * 32 + w;
    float acc = row_dot<16>(W, ty, row, x, sx, lane);
    if (lane == 0) sy[w] = acc + add[row];
    __syncthreads();
    if (w == 0) prod_rows32(P, blockIdx.x, sy[lane], lane);
}
// router: 256 F32 rows x 2048 on u (post-norm weighted, unscaled); K split in 4 slices; raw partial logits only
__global__ void __launch_bounds__(256) k_router2(const float* __restrict__ Wr, const float* __restrict__ u, float* rp4) {
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), g = blockIdx.y;
    const float4* w4 = (const float4*)(Wr + (size_t)row * 2048 + g * 512);
    const float4* x4 = (const float4*)(u + g * 512);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { float4 w = __ldg(w4 + i * 32 + lane), v = x4[i * 32 + lane]; acc += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w; }
    acc = warp_allsum(acc);
    if (lane == 0) rp4[g * 256 + row] = acc;
}
// gate/up of the 8 routed experts + shared expert. Prologue (every block): finish the router (scale, top 8, softmax)
// and the shared-expert gate; block 0 publishes sel/wts for the down kernel.
__global__ void __launch_bounds__(256) k_gate_up2(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                  const uint8_t* __restrict__ Wgs, const uint8_t* __restrict__ Wus,
                                                  const float* __restrict__ u, const float* __restrict__ sxr,
                                                  const float* rp4, const float* ssp, const float* gp, float eps, int tsh,
                                                  int* sel_out, float* wts_out, float* h) {
    const int NFF = 512, NB = 8;
    __shared__ float sw[9];
    __shared__ int ss[8];
    int t = threadIdx.x, lane = t & 31;
    float scale = norm_scale(ssp, eps, lane);
    if (t < 32) {   // warp 0: top 8 of the 256 router logits by 8 rounds of a warp argmax (ties -> lower index)
        float v[8], top[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { int ix = lane + 32 * i; v[i] = scale * (rp4[ix] + rp4[256 + ix] + rp4[512 + ix] + rp4[768 + ix]); }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = v[0]; int bi = lane;
#pragma unroll
            for (int i = 1; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            top[k] = bv;
            if (lane == 0) ss[k] = bi;
            if ((bi & 31) == lane) {
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i == (bi >> 5)) v[i] = -INFINITY;
            }
        }
        float gs = warp_allsum(gp[lane] + gp[lane + 32]);
        if (lane == 0) {
            float e[8], s = 0.f;
            for (int r = 0; r < 8; ++r) { e[r] = expf(top[r] - top[0]); s += e[r]; }
            for (int r = 0; r < 8; ++r) sw[r] = e[r] / s;
            sw[8] = sigm(scale * gs);
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && t < 9) { if (t < 8) sel_out[t] = ss[t]; wts_out[t] = sw[t]; }
    int nw = gridDim.x * 8;
    const size_t rowb = (size_t)NB * 144;
    for (int R = blockIdx.x * 8 + (t >> 5); R < 9 * NFF; R += nw) {
        int e = R / NFF, r = R % NFF;
        size_t off = (size_t)r * rowb;
        const uint8_t* pg; const uint8_t* pu;
        if (e < 8) { size_t eo = (size_t)ss[e] * NFF * rowb; pg = Wg + eo + off; pu = Wu + eo + off; }
        else { pg = Wgs + off; pu = Wus + off; }
        float g = 0.f, up = 0.f;
        if (e == 8 && tsh == T_Q8R) {
            pg = Wgs + (size_t)r * 2176; pu = Wus + (size_t)r * 2176;
#pragma unroll
            for (int b = 0; b < NB; ++b) { g += q8r_dot8(pg, 2048, b * 256 + lane * 8, u); up += q8r_dot8(pu, 2048, b * 256 + lane * 8, u); }
        } else {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                g += q4k_lane(pg + b * 144, lane, u + b * 256, sxr + b * 8);
                up += q4k_lane(pu + b * 144, lane, u + b * 256, sxr + b * 8);
            }
        }
        g = warp_sum(g) * scale; up = warp_sum(up) * scale;
        if (lane == 0) h[R] = sw[e] * (g * sigm(g)) * up;
    }
}
// expert down projections (8 routed + shared, weights already in h) + residual. 64 blocks x 1024 threads.
template <int TY>
__global__ void __launch_bounds__(1024) k_down2(const uint8_t* __restrict__ Wd, const uint8_t* __restrict__ Wds, const int* sel,
                                                const float* __restrict__ h, const float* add, int tds, Prod P) {
    const int ROWS = 2048, NFF = 512, NB = 2, BS = TY == T_Q6K ? 210 : 144;
    __shared__ float shs[9 * 16], sy[32];
    if (TY == T_Q4K) {
        if (threadIdx.x < 9 * 16) {
            const float4* h4 = (const float4*)(h + threadIdx.x * 32);
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) { float4 v = h4[k]; s += v.x + v.y + v.z + v.w; }
            shs[threadIdx.x] = s;
        }
        __syncthreads();
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, row = blockIdx.x * 32 + w;
    const size_t rowb = (size_t)NB * BS;
    int se[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) se[e] = sel[e];
    float acc = 0.f;
#pragma unroll
    for (int e = 0; e < 9; ++e) {
        if (e == 8 && tds == T_Q8R) {
            const uint8_t* rq = Wds + (size_t)row * 544;
            acc += q8r_dot8(rq, 512, lane * 8, h + 8 * NFF) + q8r_dot8(rq, 512, 256 + lane * 8, h + 8 * NFF);
            continue;
        }
        const uint8_t* rp = (e < 8 ? Wd + (size_t)se[e] * ROWS * rowb : Wds) + (size_t)row * rowb;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (TY == T_Q6K) acc += q6k_lane(rp + b * BS, lane, h + e * NFF + b * 256);
            else acc += q4k_lane(rp + b * BS, lane, h + e * NFF + b * 256, shs + e * 16 + b * 8);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) sy[w] = acc + add[row];
    __syncthreads();
    if (w == 0) prod_rows32(P, blockIdx.x, sy[lane], lane);
}

// ---------------------------------------------------------------- decode attention, split-K (flash decoding)
// prep: q heads normalized + rotated + pre-scaled into qa; this position's K and V into the cache.
static const int DCH = 64;            // keys per chunk
__global__ void __launch_bounds__(256) k_dattn_prep(const float* Qf, const float* Kr, const float* Vr, const float* qnw,
                                                    const float* knw, __half* Kc, __half* Vc, float* qa, const int* pos,
                                                    float theta_scale, float eps) {
    __shared__ float xs[256], red[8];
    int b = blockIdx.x, d = threadIdx.x;
    float x = b < 16 ? Qf[b * 512 + d] : Kr[(b - 16) * 256 + d];
    float tot = block256_sum(x * x, red);
    x = x * rsqrtf(tot / 256.f + eps) * (b < 16 ? qnw[d] : knw[d]);
    xs[d] = x;
    __syncthreads();
    int p = *pos;
    if (d < 64) {
        int i = d & 31;
        float th = (float)p * powf(theta_scale, (float)i), sn, cs;
        sincosf(th, &sn, &cs);
        x = d < 32 ? xs[i] * cs - xs[i + 32] * sn : xs[i] * sn + xs[i + 32] * cs;
    }
    if (b < 16) qa[b * 256 + d] = x * 0.0625f;
    else {
        size_t off = ((size_t)p * 2 + (b - 16)) * 256 + d;
        Kc[off] = __float2half(x);
        Vc[off] = __float2half(Vr[(b - 16) * 256 + d]);
    }
}
// grid (G, 2 KV heads): block loops over chunks c = blockIdx.x, +G, ...; warp w = query head kvh*8+w. Keys go through
// shared memory 32 at a time (lane = key for scores, lane = 8 dims for P.V). Writes unnormalized partial outputs.
__global__ void __launch_bounds__(256) k_dattn_split(const float* qa, const __half* Kc, const __half* Vc, const int* pos,
                                                     float* Op, float* Mp, float* Lp) {
    __shared__ float qs[8 * 256];
    __shared__ __align__(16) __half Ks[32 * 258];
    __shared__ __align__(16) __half Vs[32 * 256];
    int kvh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int n = *pos + 1, nch = (n + DCH - 1) / DCH;
    if ((int)blockIdx.x >= nch) return;
    for (int i = tid; i < 8 * 256; i += 256) qs[i] = qa[kvh * 8 * 256 + i];
    const float* q = qs + w * 256;
    for (int c = blockIdx.x; c < nch; c += gridDim.x) {
        float m = -INFINITY, l = 0.f, o[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = 0.f;
        for (int kb = 0; kb < DCH / 32; ++kb) {
            int k0 = c * DCH + kb * 32;
            if (k0 >= n) break;
            __syncthreads();
            for (int i = tid; i < 32 * 128; i += 256) {
                int j = i >> 7, d2 = i & 127, key = k0 + j;
                __half2 v = key < n ? ((const __half2*)(Kc + ((size_t)key * 2 + kvh) * 256))[d2] : __floats2half2_rn(0.f, 0.f);
                ((__half2*)(Ks + j * 258))[d2] = v;
            }
            for (int i = tid; i < 32 * 32; i += 256) {
                int j = i >> 5, cc = i & 31, key = k0 + j;
                uint4 v = key < n ? *(const uint4*)(Vc + ((size_t)key * 2 + kvh) * 256 + cc * 8) : make_uint4(0, 0, 0, 0);
                *(uint4*)(Vs + j * 256 + cc * 8) = v;
            }
            __syncthreads();
            const __half2* kr = (const __half2*)(Ks + lane * 258);
            float sc = 0.f;
#pragma unroll 8
            for (int d2 = 0; d2 < 128; ++d2) { float2 kf = __half22float2(kr[d2]); sc += kf.x * q[2 * d2] + kf.y * q[2 * d2 + 1]; }
            float sv = k0 + lane < n ? sc : -INFINITY;
            float mb = sv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            float nm = fmaxf(m, mb);
            float corr = m == -INFINITY ? 0.f : expf(m - nm);
            float pr = sv == -INFINITY ? 0.f : expf(sv - nm);
            l = l * corr + warp_allsum(pr);
#pragma unroll
            for (int d = 0; d < 8; ++d) o[d] *= corr;
            for (int jj = 0; jj < 32; ++jj) {
                float pj = __shfl_sync(0xffffffffu, pr, jj);
                uint4 raw = *(const uint4*)(Vs + jj * 256 + lane * 8);
                const __half2* hv = (const __half2*)&raw;
#pragma unroll
                for (int d = 0; d < 4; ++d) { float2 f = __half22float2(hv[d]); o[2 * d] += pj * f.x; o[2 * d + 1] += pj * f.y; }
            }
            m = nm;
        }
        size_t base = ((size_t)c * 2 + kvh) * 8 + w;
#pragma unroll
        for (int d = 0; d < 8; ++d) Op[base * 256 + lane * 8 + d] = o[d];
        if (lane == 0) { Mp[base] = m; Lp[base] = l; }
    }
}
// combine the chunks of each query head, apply the sigmoid gate, write the output and its 32-wide sums
__global__ void __launch_bounds__(256) k_dattn_combine(const float* Op, const float* Mp, const float* Lp, const float* Qf,
                                                       const int* pos, float* out, float* sxo) {
    int h = blockIdx.x, d = threadIdx.x, kvh = h >> 3, hw = h & 7, lane = d & 31, w = d >> 5;
    int n = *pos + 1, nch = (n + DCH - 1) / DCH;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, Mp[((size_t)c * 2 + kvh) * 8 + hw]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < nch; ++c) {
        size_t i = ((size_t)c * 2 + kvh) * 8 + hw;
        float f = expf(Mp[i] - M);
        num += f * Op[i * 256 + d];
        den += f * Lp[i];
    }
    float acc = num / den * sigm(Qf[h * 512 + 256 + d]);
    out[h * 256 + d] = acc;
    float gs = warp_sum(acc);
    if (lane == 0) sxo[h * 8 + w] = gs;
}

// ================================================================== gated delta net (one block of 1024 threads per value head)
// cq: conv+SiLU output [q(16x128) | k(16x128) | v(32x128)]. State S per head is stored row j = value index, contiguous
// over key index i (S_math[i][j]). Per token: S *= exp(g); d = (v - S^T k) * beta; S += k d^T; o = S^T q / sqrt(128).
// Then o goes through RMS norm (ssm_norm) times SiLU(z). Writes out (32x128) and its 32-wide sums for the next Q4_K gemv.
__global__ void __launch_bounds__(1024) k_gdn(float* __restrict__ S, const float* __restrict__ cq, const float* __restrict__ z,
                      const float* braw, const float* araw, const float* dtb, const float* A, const float* nw,
                      float* out, float* sxo, float eps) {
    __shared__ float qs[128], ks[128], os[128], red[32];
    __shared__ float sh_g, sh_b, inv_q, inv_k;
    int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, hk = h & 15;
    float qv = t < 128 ? cq[hk * 128 + t] : 0.f;
    float kv = (t >= 128 && t < 256) ? cq[2048 + hk * 128 + (t - 128)] : 0.f;
    float sq = warp_sum(qv * qv + kv * kv);
    if (lane == 0) red[w] = sq;
    __syncthreads();
    if (t == 0) {
        inv_q = rsqrtf(red[0] + red[1] + red[2] + red[3] + eps);
        inv_k = rsqrtf(red[4] + red[5] + red[6] + red[7] + eps);
        sh_b = sigm(braw[h]);
        float al = araw[h] + dtb[h];
        float sp = al > 20.f ? al : log1pf(expf(al));
        sh_g = expf(sp * A[h]);
    }
    __syncthreads();
    if (t < 128) qs[t] = qv * inv_q; else if (t < 256) ks[t - 128] = kv * inv_k;
    __syncthreads();
    float k0 = ks[lane], k1 = ks[lane + 32], k2 = ks[lane + 64], k3 = ks[lane + 96];
    float q0 = qs[lane], q1 = qs[lane + 32], q2 = qs[lane + 64], q3 = qs[lane + 96];
    float eg = sh_g, beta = sh_b;
    const float scale = 0.08838834764831845f; // 1/sqrt(128)
    float rr[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float* row = S + ((size_t)h * 128 + w * 4 + r) * 128;
        rr[r][0] = row[lane]; rr[r][1] = row[lane + 32]; rr[r][2] = row[lane + 64]; rr[r][3] = row[lane + 96];
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int j = w * 4 + r;
        float* row = S + ((size_t)h * 128 + j) * 128;
        float r0 = rr[r][0] * eg, r1 = rr[r][1] * eg, r2 = rr[r][2] * eg, r3 = rr[r][3] * eg;
        float sk = warp_allsum(r0 * k0 + r1 * k1 + r2 * k2 + r3 * k3);
        float d = (cq[4096 + h * 128 + j] - sk) * beta;
        r0 += d * k0; r1 += d * k1; r2 += d * k2; r3 += d * k3;
        row[lane] = r0; row[lane + 32] = r1; row[lane + 64] = r2; row[lane + 96] = r3;
        float o = warp_allsum(r0 * q0 + r1 * q1 + r2 * q2 + r3 * q3) * scale;
        if (lane == 0) os[j] = o;
    }
    __syncthreads();
    float ov = t < 128 ? os[t] : 0.f;
    float s2 = warp_sum(ov * ov);
    if (lane == 0 && w < 4) red[w] = s2;
    __syncthreads();
    if (t < 128) {
        float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
        float zz = z[h * 128 + t];
        float y = ov * inv * nw[t] * (zz * sigm(zz));
        out[h * 128 + t] = y;
        float gs = warp_sum(y);
        if (lane == 0) sxo[h * 4 + w] = gs;
    }
}

// ================================================================== full attention, one block (256 threads) per query head
// q/k RMS norm, NeoX rotation on the first 64 dims (IMRoPE with text positions reduces to this), fp16 KV cache,
// GQA (query head h reads KV head h/8), softmax, sigmoid gate. Blocks with h%8==0 also write this position to the cache.
__global__ void __launch_bounds__(256) k_attn(const float* __restrict__ Qf, const float* __restrict__ Kr, const float* __restrict__ Vr,
                       const float* qnw, const float* knw, __half* Kc, __half* Vc, const int* pos, float theta_scale, float eps,
                       float* scr, int maxctx, float* out, float* sxo, float scale) {
    __shared__ float qs[256], ks[256], tq[256], tk[256], red[8];
    int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, kvh = h >> 3;
    int p = *pos, n = p + 1;
    float qv = Qf[h * 512 + t], kv = Kr[kvh * 256 + t];
    float sq = block256_sum(qv * qv, red);
    float sk = block256_sum(kv * kv, red);
    tq[t] = qv * rsqrtf(sq / 256.f + eps) * qnw[t];
    tk[t] = kv * rsqrtf(sk / 256.f + eps) * knw[t];
    __syncthreads();
    float qo = tq[t], ko = tk[t];
    if (t < 64) {
        int i = t & 31;
        float th = (float)p * powf(theta_scale, (float)i), sn, cs;
        sincosf(th, &sn, &cs);
        qo = t < 32 ? tq[i] * cs - tq[i + 32] * sn : tq[i] * sn + tq[i + 32] * cs;
        ko = t < 32 ? tk[i] * cs - tk[i + 32] * sn : tk[i] * sn + tk[i + 32] * cs;
    }
    __half kh = __float2half(ko), vh = __float2half(Vr[kvh * 256 + t]);
    qs[t] = qo;
    ks[t] = __half2float(kh);   // the cache holds fp16; use the same rounded value for this position
    if ((h & 7) == 0) { size_t off = ((size_t)p * 2 + kvh) * 256 + t; Kc[off] = kh; Vc[off] = vh; }
    __syncthreads();
    float* s = scr + (size_t)h * maxctx;
    float qr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = qs[lane * 8 + i];
    float mx = -INFINITY;
    for (int j = w; j < n; j += 8) {
        float acc = 0.f;
        if (j < p) {
            uint4 raw = *(const uint4*)(Kc + ((size_t)j * 2 + kvh) * 256 + lane * 8);
            const __half2* hp = (const __half2*)&raw;
#pragma unroll
            for (int i = 0; i < 4; ++i) { float2 f = __half22float2(hp[i]); acc += f.x * qr[2 * i] + f.y * qr[2 * i + 1]; }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc += ks[lane * 8 + i] * qr[i];
        }
        acc = warp_allsum(acc) * scale;
        if (lane == 0) s[j] = acc;
        mx = fmaxf(mx, acc);
    }
    if (lane == 0) red[w] = mx;
    __syncthreads();
    float M = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) M = fmaxf(M, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int j = t; j < n; j += 256) { float e = expf(s[j] - M); s[j] = e; sum += e; }
    float tot = block256_sum(sum, red);
    const __half* vp = Vc + (size_t)kvh * 256 + t;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int j = 0;
    for (; j + 4 <= p; j += 4) {
        a0 += s[j] * __half2float(vp[(size_t)j * 512]);
        a1 += s[j + 1] * __half2float(vp[(size_t)(j + 1) * 512]);
        a2 += s[j + 2] * __half2float(vp[(size_t)(j + 2) * 512]);
        a3 += s[j + 3] * __half2float(vp[(size_t)(j + 3) * 512]);
    }
    for (; j < p; ++j) a0 += s[j] * __half2float(vp[(size_t)j * 512]);
    float acc = a0 + a1 + a2 + a3 + s[p] * __half2float(vh);
    acc = acc / tot * sigm(Qf[h * 512 + 256 + t]);
    out[h * 256 + t] = acc;
    float gs = warp_sum(acc);
    if (lane == 0) sxo[h * 8 + w] = gs;
}

// ================================================================== top-k of the logits, on the GPU (bitonic sort per 2048 chunk)
__global__ void k_topk_stage(const float* __restrict__ inv, const int* __restrict__ ini, int n, int chunk,
                             float* outv, int* outi) {
    __shared__ float sv[2048];
    __shared__ int si[2048];
    int base = blockIdx.x * chunk;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        int g = base + i;
        bool ok = i < chunk && g < n;
        float v = ok ? inv[g] : -INFINITY;
        if (v != v) v = -INFINITY;
        sv[i] = v;
        si[i] = ok ? (ini ? ini[g] : g) : 0x7fffffff;
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    float a = sv[i], b = sv[ixj];
                    int ia = si[i], ib = si[ixj];
                    bool a_first = (a > b) || (a == b && ia < ib);
                    bool desc = (i & k) == 0;
                    if (desc ? !a_first : a_first) { sv[i] = b; sv[ixj] = a; si[i] = ib; si[ixj] = ia; }
                }
            }
            __syncthreads();
        }
    if (threadIdx.x < TOPK) { outv[blockIdx.x * TOPK + threadIdx.x] = sv[threadIdx.x]; outi[blockIdx.x * TOPK + threadIdx.x] = si[threadIdx.x]; }
}

// ================================================================== GGUF reader
struct GT { int type; int nd; uint64_t ne[4]; uint64_t off; uint64_t nbytes; uint8_t* dev; };
struct GGUF {
    std::map<std::string, double> num;
    std::map<std::string, std::string> str;
    std::map<std::string, GT> t;
    uint64_t data_off = 0, data_size = 0;
};
static uint64_t type_bytes(int ty, uint64_t n) {
    switch (ty) {
        case T_F32: return n * 4;
        case T_F16: return n * 2;
        case 30: return n * 2;              // BF16
        case T_Q8_0: return n / 32 * 34;
        case 2: return n / 32 * 18;         // Q4_0
        case 10: return n / 256 * 84;       // Q2_K
        case 11: return n / 256 * 110;      // Q3_K
        case T_Q4K: return n / 256 * 144;
        case T_Q5K: return n / 256 * 176;
        case T_Q6K: return n / 256 * 210;
        default: return 0;
    }
}
struct Rd {
    FILE* f;
    bool ok = true;
    template <class T> T get() { T v{}; if (fread(&v, sizeof v, 1, f) != 1) ok = false; return v; }
    std::string s() { uint64_t n = get<uint64_t>(); if (!ok || n > (1u << 24)) { ok = false; return ""; } std::string r(n, '\0'); if (n && fread(&r[0], 1, n, f) != n) ok = false; return r; }
    double scalar(uint32_t ty) {
        switch (ty) {
            case 0: return get<uint8_t>(); case 1: return get<int8_t>(); case 2: return get<uint16_t>(); case 3: return get<int16_t>();
            case 4: return get<uint32_t>(); case 5: return get<int32_t>(); case 6: return get<float>(); case 7: return get<uint8_t>();
            case 10: return (double)get<uint64_t>(); case 11: return (double)get<int64_t>(); case 12: return get<double>();
        }
        ok = false; return 0;
    }
};
static bool gguf_read(const char* path, GGUF& g) {
    FILE* f = fopen(path, "rb");
    if (!f) FAIL("cannot open %s", path);
    std::vector<char> buf(1 << 22);
    setvbuf(f, buf.data(), _IOFBF, buf.size());
    Rd r{f};
    uint32_t magic = r.get<uint32_t>(), ver = r.get<uint32_t>();
    if (magic != 0x46554747u || ver < 2) { fclose(f); FAIL("not a GGUF v2/v3 file"); }
    uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
    for (uint64_t i = 0; i < nkv && r.ok; ++i) {
        std::string key = r.s();
        uint32_t ty = r.get<uint32_t>();
        if (ty == 8) g.str[key] = r.s();
        else if (ty == 9) {
            uint32_t et = r.get<uint32_t>(); uint64_t n = r.get<uint64_t>();
            for (uint64_t k = 0; k < n && r.ok; ++k) { if (et == 8) r.s(); else r.scalar(et); }
            g.num[key + ".count"] = (double)n;
        } else g.num[key] = r.scalar(ty);
    }
    uint64_t align = g.num.count("general.alignment") ? (uint64_t)g.num["general.alignment"] : 32;
    for (uint64_t i = 0; i < nt && r.ok; ++i) {
        std::string name = r.s();
        GT t{}; t.nd = (int)r.get<uint32_t>();
        uint64_t n = 1;
        for (int d = 0; d < 4; ++d) t.ne[d] = 1;
        for (int d = 0; d < t.nd && d < 4; ++d) { t.ne[d] = r.get<uint64_t>(); n *= t.ne[d]; }
        t.type = (int)r.get<uint32_t>();
        t.off = r.get<uint64_t>();
        t.nbytes = type_bytes(t.type, n);
        g.t[name] = t;
    }
    if (!r.ok) { fclose(f); FAIL("truncated or unsupported GGUF header"); }
    uint64_t here = (uint64_t)ftell(f);
#ifdef _WIN32
    here = (uint64_t)_ftelli64(f);
#endif
    g.data_off = (here + align - 1) / align * align;
    fseek64(f, 0, SEEK_END);
#ifdef _WIN32
    uint64_t fsz = (uint64_t)_ftelli64(f);
#else
    uint64_t fsz = (uint64_t)ftello(f);
#endif
    g.data_size = fsz - g.data_off;
    fclose(f);
    return true;
}

// ================================================================== engine
struct Layer {
    bool recr;
    const float *attn_norm, *post_norm;
    const uint8_t *qkv, *gate, *beta, *alpha, *ssm_out; int t_qkv, t_gate, t_beta, t_alpha, t_ssm_out;
    const float *conv_w, *dt_bias, *ssm_a, *ssm_norm; float *conv_s, *S;
    const uint8_t *q, *k, *v, *o; int t_q, t_k, t_v, t_o; const float *qn, *kn; __half *Kc, *Vc;
    const float *router, *gsh; const uint8_t *wg, *wu, *wd, *wgs, *wus, *wds; int t_wd, t_gs, t_ds;
};
struct PF;
struct Burst;
struct Engine {
    GGUF g;
    std::string path;
    int dev = 0, ctx = 0, n_vocab = 0, ne = 2048, nff = 512, nexp = 256;
    float eps = 1e-6f, theta_scale = 0.f;
    uint8_t* wbase = nullptr;
    std::vector<Layer> L;
    const uint8_t *embd = nullptr, *head = nullptr; int t_embd = 0, t_head = 0; const float* out_norm = nullptr;
    float *xa, *xb, *xn, *sx, *big, *zb, *cq, *bb, *ab, *kk, *vv, *qa, *v2, *sx2, *rl, *wts, *hb, *hl, *scr, *tv1, *tv2, *tv3;
    int *sel, *pos, *toks, *ti1, *ti2, *ti3;
    unsigned* counter = nullptr;
    float* part = nullptr;            // split-K partials (4 x 2048)
    int split = 1;
    int sms = 128, occ_mv8 = 1, occ_gu = 1;
    int tf = 1;                       // tail-free decode path (SPW_V1=1 for the old one)
    float *u2 = nullptr, *sxr = nullptr, *ssp = nullptr, *gp = nullptr;
    float *dOp = nullptr, *dMp = nullptr, *dLp = nullptr;   // split-K decode attention partials                    // split-K decode kernels on (SPW_NOSPLIT=1 turns them off)
    int* h_tok = nullptr; float* h_topv = nullptr; int* h_topi = nullptr;
    cudaStream_t s = nullptr;
    cudaGraphExec_t g_full = nullptr, g_body = nullptr;
    int hpos = 0;                    // host mirror of pos
    double load_s = 0, weights_gib = 0;
    std::string devname;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    struct Ckpt { float* buf = nullptr; int pos = -1; };
    Ckpt ck[4];
    PF* pf = nullptr;
    int batch = 1;           // batched prefill on
    Burst* bu = nullptr;
    std::vector<int> htoks;  // host mirror of the tokens fed so far (for the copy drafter)
    int spec = 0, spec_minm = 4, spec_mink = 4, n_q8r = 0;
    // draft store: token runs of earlier outputs (the caller keeps them on disk), -1 between runs; 4-gram index
    std::vector<int> store; std::vector<uint32_t> sidx; int store_minm = 6;
    long long st_sbursts = 0, st_sdrafted = 0, st_saccepted = 0;
    long long st_bursts = 0, st_drafted = 0, st_accepted = 0, st_singles = 0;
    int* h_pos = nullptr;
    // MTP draft block (mtp.inc)
    bool has_mtp = false; int mtp_on = 0;
    Layer mtp{}; const uint8_t* eh_proj = nullptr; int t_eh = 0;
    const float *m_enorm = nullptr, *m_hnorm = nullptr, *m_shnorm = nullptr;
    float *mh = nullptr, *mdh = nullptr, *mcat = nullptr, *msx = nullptr, *mzero = nullptr, *mx = nullptr, *my = nullptr;
    float *mov = nullptr, *mlv = nullptr;
    int *mtok = nullptr, *mpos = nullptr, *mstep = nullptr, *mlist = nullptr, *moi = nullptr;
    cudaGraphExec_t g_mtp = nullptr;
    int mtp_kmax = 8, mtp_kmin = 2; float mtp_margin = 1.0f, mtp_cmin = 0.2f, mtp_gain = 0.9f;
    // reduced draft head: rows [0, mtp_base) plus mext[0 .. mext_n) (tokens seen in the context); 0 = full head
    int mtp_base = 32768, mext_n = 0; int *mext = nullptr, *mnext = nullptr;
    std::vector<unsigned char> mseen; std::vector<int> h_ext; size_t msynced = 0;
    long long st_mbursts = 0, st_mdrafted = 0, st_maccepted = 0, st_mwasted = 0;
};

static const uint8_t* W(Engine& e, const std::string& n, int* ty = nullptr, bool req = true) {
    auto it = e.g.t.find(n);
    if (it == e.g.t.end()) { if (req) g_err = "missing tensor " + n; return nullptr; }
    if (ty) *ty = it->second.type;
    return e.wbase + it->second.off;
}
static bool is_matrix_type(int t) { return t == T_Q4K || t == T_Q6K || t == T_F32 || t == T_Q8R; }
// Q8_0 rows -> Q8R in place (same bytes per row): one block per row, the row staged in shared memory.
__global__ void k_q8_to_q8r(uint8_t* W, int K) {
    __shared__ uint8_t buf[4352];
    int nbytes = K / 32 * 34;
    uint8_t* row = W + (size_t)blockIdx.x * nbytes;
    for (int i = threadIdx.x; i < nbytes; i += blockDim.x) buf[i] = row[i];
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += blockDim.x) row[i] = buf[(i >> 5) * 34 + 2 + (i & 31)];
    for (int j = threadIdx.x; j < K / 32; j += blockDim.x) { row[K + 2 * j] = buf[j * 34]; row[K + 2 * j + 1] = buf[j * 34 + 1]; }
}
static bool q8r(Engine& e, const uint8_t* w, int* ty, int K, int rows) {
    if (!w || *ty != T_Q8_0) return true;
    if (K > 4096 || K % 256) FAIL("Q8_0 tensor with row length %d not supported", K);
    k_q8_to_q8r<<<rows, 256, 0, e.s>>>((uint8_t*)w, K);
    CKB(cudaGetLastError());
    *ty = T_Q8R; e.n_q8r++;
    return true;
}

// Blocks (8 warps each) so that every warp handles the same number of rows and all blocks are resident at once.
static int bal_grid(Engine& e, int rows, int occ) {
    long long slots = (long long)e.sms * std::max(1, occ) * 8;
    long long per = (rows + slots - 1) / slots;
    long long warps = (rows + per - 1) / per;
    return (int)((warps + 7) / 8);
}
static Tail mk_tail(Engine& e, const float* nw, const float* gsh, bool inc_pos) {
    return Tail{nw, gsh, e.xn, e.sx, e.wts, inc_pos ? e.pos : nullptr, e.counter, e.eps};
}
// One decoder layer. On entry e.xn/e.sx hold attn_norm(x) (written by the previous kernel's tail).
static void layer(Engine& e, size_t il, float*& x, float*& y) {
    const Layer& l = e.L[il];
    MV m{}, o{};
    if (l.recr) {
        m.W[0] = l.qkv; m.ty[0] = l.t_qkv; m.rows[0] = 8192; m.y[0] = e.big;
        m.W[1] = l.gate; m.ty[1] = l.t_gate; m.rows[1] = 4096; m.y[1] = e.zb;
        m.W[2] = l.beta; m.ty[2] = l.t_beta; m.rows[2] = 32; m.y[2] = e.bb;
        m.W[3] = l.alpha; m.ty[3] = l.t_alpha; m.rows[3] = 32; m.y[3] = e.ab;
        m.n = 4; m.conv_w = l.conv_w; m.conv_s = l.conv_s; m.conv_out = e.cq;
        k_mv<8><<<bal_grid(e, 8192 + 4096 + 64, e.occ_mv8), 256, 0, e.s>>>(m, e.xn, e.sx);
        k_gdn<<<32, 1024, 0, e.s>>>(l.S, e.cq, e.zb, e.bb, e.ab, l.dt_bias, l.ssm_a, l.ssm_norm, e.v2, e.sx2, e.eps);
        o.W[0] = l.ssm_out; o.ty[0] = l.t_ssm_out;
    } else {
        m.W[0] = l.q; m.ty[0] = l.t_q; m.rows[0] = 8192; m.y[0] = e.big;
        m.W[1] = l.k; m.ty[1] = l.t_k; m.rows[1] = 512; m.y[1] = e.kk;
        m.W[2] = l.v; m.ty[2] = l.t_v; m.rows[2] = 512; m.y[2] = e.vv;
        m.n = 3;
        k_mv<8><<<bal_grid(e, 8192 + 1024, e.occ_mv8), 256, 0, e.s>>>(m, e.xn, e.sx);
        k_attn<<<16, 256, 0, e.s>>>(e.big, e.kk, e.vv, l.qn, l.kn, l.Kc, l.Vc, e.pos, e.theta_scale, e.eps, e.scr, e.ctx,
                                    e.v2, e.sx2, 0.0625f);
        o.W[0] = l.o; o.ty[0] = l.t_o;
    }
    // output projection + residual (K split in 4); tail: post-attention norm and the shared expert's gate
    if ((o.ty[0] == T_Q4K || o.ty[0] == T_Q6K) && e.split)
        k_oproj<4><<<dim3(e.ne / 8, 4), 256, 0, e.s>>>(o.W[0], o.ty[0], e.v2, e.sx2, e.part, y, x, mk_tail(e, l.post_norm, l.gsh, false));
    else {
        o.rows[0] = e.ne; o.y[0] = y; o.n = 1; o.add = x; o.tail = mk_tail(e, l.post_norm, l.gsh, false);
        k_mv<16><<<e.ne / 8, 256, 0, e.s>>>(o, e.v2, e.sx2);
    }
    std::swap(x, y);
    // MoE: router (+ top 8 in its last block), gate/up, down + residual; tail: next layer's attn_norm or the output norm
    if (e.split) k_router4<<<dim3(e.nexp / 8, 4), 256, 0, e.s>>>(l.router, e.xn, e.part, e.sel, e.wts, e.counter);
    else k_router<<<e.nexp / 8, 256, 0, e.s>>>(l.router, e.xn, e.rl, e.sel, e.wts, e.counter);
    k_gate_up<<<bal_grid(e, 9 * e.nff, e.occ_gu), 256, 0, e.s>>>(l.wg, l.wu, l.wgs, l.wus, e.sel, e.wts, e.xn, e.sx, e.hb);
    bool last = il + 1 == e.L.size();
    Tail nt = last ? mk_tail(e, e.out_norm, nullptr, true) : mk_tail(e, e.L[il + 1].attn_norm, nullptr, false);
    if (e.split) {
        if (l.t_wd == T_Q6K) k_down3<T_Q6K><<<dim3(e.ne / 8, 3), 256, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, e.part, y, x, nt);
        else k_down3<T_Q4K><<<dim3(e.ne / 8, 3), 256, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, e.part, y, x, nt);
    } else if (l.t_wd == T_Q6K) k_down<T_Q6K><<<e.ne / 8, 256, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, y, x, nt);
    else k_down<T_Q4K><<<e.ne / 8, 256, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, y, x, nt);
    std::swap(x, y);
}
static Prod mk_prod(Engine& e, float* y, const float* nw, const float* gsh, bool inc_pos) {
    return Prod{y, e.u2, e.sxr, e.ssp, e.gp, nw, gsh, inc_pos ? e.pos : nullptr};
}
// v2 layer: on entry e.u2/e.sxr/e.ssp describe attn_norm(x) (written by the previous producer).
static void layer2(Engine& e, size_t il, float*& x, float*& y) {
    const Layer& l = e.L[il];
    MV m{};
    m.ssp = e.ssp; m.eps = e.eps;
    const uint8_t* Wo; int to;
    if (l.recr) {
        m.W[0] = l.qkv; m.ty[0] = l.t_qkv; m.rows[0] = 8192; m.y[0] = e.big;
        m.W[1] = l.gate; m.ty[1] = l.t_gate; m.rows[1] = 4096; m.y[1] = e.zb;
        m.W[2] = l.beta; m.ty[2] = l.t_beta; m.rows[2] = 32; m.y[2] = e.bb;
        m.W[3] = l.alpha; m.ty[3] = l.t_alpha; m.rows[3] = 32; m.y[3] = e.ab;
        m.n = 4; m.conv_w = l.conv_w; m.conv_s = l.conv_s; m.conv_out = e.cq;
        k_mv<8><<<(8192 + 4096 + 64) / 8, 256, 0, e.s>>>(m, e.u2, e.sxr);
        k_gdn<<<32, 1024, 0, e.s>>>(l.S, e.cq, e.zb, e.bb, e.ab, l.dt_bias, l.ssm_a, l.ssm_norm, e.v2, e.sx2, e.eps);
        Wo = l.ssm_out; to = l.t_ssm_out;
    } else {
        m.W[0] = l.q; m.ty[0] = l.t_q; m.rows[0] = 8192; m.y[0] = e.big;
        m.W[1] = l.k; m.ty[1] = l.t_k; m.rows[1] = 512; m.y[1] = e.kk;
        m.W[2] = l.v; m.ty[2] = l.t_v; m.rows[2] = 512; m.y[2] = e.vv;
        m.n = 3;
        k_mv<8><<<(8192 + 1024) / 8, 256, 0, e.s>>>(m, e.u2, e.sxr);
        k_dattn_prep<<<18, 256, 0, e.s>>>(e.big, e.kk, e.vv, l.qn, l.kn, l.Kc, l.Vc, e.qa, e.pos, e.theta_scale, e.eps);
        k_dattn_split<<<dim3(std::min(128, (e.ctx + DCH - 1) / DCH), 2), 256, 0, e.s>>>(e.qa, l.Kc, l.Vc, e.pos, e.dOp, e.dMp, e.dLp);
        k_dattn_combine<<<16, 256, 0, e.s>>>(e.dOp, e.dMp, e.dLp, e.big, e.pos, e.v2, e.sx2);
        Wo = l.o; to = l.t_o;
    }
    k_oproj2<<<64, 1024, 0, e.s>>>(Wo, to, e.v2, e.sx2, x, mk_prod(e, y, l.post_norm, l.gsh, false));
    std::swap(x, y);
    k_router2<<<dim3(e.nexp / 8, 4), 256, 0, e.s>>>(l.router, e.u2, e.part);
    k_gate_up2<<<bal_grid(e, 9 * e.nff, e.occ_gu), 256, 0, e.s>>>(l.wg, l.wu, l.wgs, l.wus, e.u2, e.sxr, e.part, e.ssp, e.gp,
                                                                 e.eps, l.t_gs, e.sel, e.wts, e.hb);
    bool last = il + 1 == e.L.size();
    Prod pd = mk_prod(e, y, last ? e.out_norm : e.L[il + 1].attn_norm, nullptr, last);
    if (l.t_wd == T_Q6K) k_down2<T_Q6K><<<64, 1024, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, x, l.t_ds, pd);
    else k_down2<T_Q4K><<<64, 1024, 0, e.s>>>(l.wd, l.wds, e.sel, e.hb, x, l.t_ds, pd);
    std::swap(x, y);
}
#include "prefill.inc"
#include "mtp.inc"

// One token through the model. with_head: also the output head and the on-GPU top-k. The last down kernel advances pos.
static void forward(Engine& e, bool with_head) {
    float* x = e.xa; float* y = e.xb;
    if (e.tf) {
        if (e.has_mtp && e.mtp_on) mtp_catchup(e);     // this position's K/V for the MTP block (needs the previous h)
        k_embed2<<<64, 32, 0, e.s>>>(e.embd, e.t_embd, e.toks, e.pos, mk_prod(e, x, e.L[0].attn_norm, nullptr, false));
        for (size_t il = 0; il < e.L.size(); ++il) layer2(e, il, x, y);
        if (e.has_mtp && e.mtp_on) k_save_h<<<8, 256, 0, e.s>>>(e.u2, e.ssp, e.eps, e.mh);
    } else {
        k_embed<<<e.ne / 256, 256, 0, e.s>>>(e.embd, e.t_embd, e.toks, e.pos, x, e.ne, mk_tail(e, e.L[0].attn_norm, nullptr, false));
        for (size_t il = 0; il < e.L.size(); ++il) layer(e, il, x, y);
    }
    if (with_head) {
        MV hm{};
        hm.W[0] = e.head; hm.ty[0] = e.t_head; hm.rows[0] = e.n_vocab; hm.y[0] = e.hl; hm.n = 1;
        if (e.tf) { hm.ssp = e.ssp; hm.eps = e.eps; }
        k_mv<8><<<(e.n_vocab + 7) / 8, 256, 0, e.s>>>(hm, e.tf ? e.u2 : e.xn, e.tf ? e.sxr : e.sx);
        int b1 = (e.n_vocab + 2047) / 2048;
        k_topk_stage<<<b1, 1024, 0, e.s>>>(e.hl, nullptr, e.n_vocab, 2048, e.tv1, e.ti1);
        int n2 = b1 * TOPK, b2 = (n2 + 2047) / 2048;
        k_topk_stage<<<b2, 1024, 0, e.s>>>(e.tv1, e.ti1, n2, 2048, e.tv2, e.ti2);
        int n3 = b2 * TOPK;
        k_topk_stage<<<1, 1024, 0, e.s>>>(e.tv2, e.ti2, n3, 2048, e.tv3, e.ti3);
    }
}

static int pick_device() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return -1;
    int best = 0; long long bscore = -1;
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p; cudaGetDeviceProperties(&p, i);
        long long score = (long long)(p.major * 10 + p.minor) * 1000000 + (long long)(p.totalGlobalMem >> 20);
        if (score > bscore) { bscore = score; best = i; }
    }
    return best;
}

static bool load_weights(Engine& e) {
    CKB(cudaMalloc(&e.wbase, e.g.data_size));
    FILE* f = fopen(e.path.c_str(), "rb");
    if (!f) FAIL("cannot open %s", e.path.c_str());
    setvbuf(f, nullptr, _IONBF, 0);
    const size_t CH = 64ull << 20;
    uint8_t* hb[2]; cudaEvent_t ev[2];
    CKB(cudaMallocHost(&hb[0], CH)); CKB(cudaMallocHost(&hb[1], CH));
    CKB(cudaEventCreate(&ev[0])); CKB(cudaEventCreate(&ev[1]));
    fseek64(f, (long long)e.g.data_off, SEEK_SET);
    uint64_t done = 0; int k = 0;
    while (done < e.g.data_size) {
        size_t n = (size_t)std::min<uint64_t>(CH, e.g.data_size - done);
        CKB(cudaEventSynchronize(ev[k]));
        if (fread(hb[k], 1, n, f) != n) { fclose(f); FAIL("read error at %llu", (unsigned long long)done); }
        CKB(cudaMemcpyAsync(e.wbase + done, hb[k], n, cudaMemcpyHostToDevice, e.s));
        CKB(cudaEventRecord(ev[k], e.s));
        done += n; k ^= 1;
    }
    CKB(cudaStreamSynchronize(e.s));
    fclose(f);
    cudaFreeHost(hb[0]); cudaFreeHost(hb[1]); cudaEventDestroy(ev[0]); cudaEventDestroy(ev[1]);
    e.weights_gib = (double)e.g.data_size / 1073741824.0;
    return true;
}

static bool build(Engine& e, int ctx_req) {
    GGUF& g = e.g;
    std::string arch = g.str.count("general.architecture") ? g.str["general.architecture"] : "";
    if (arch != "qwen35moe") FAIL("native engine supports qwen35moe, this file is %s", arch.c_str());
    auto num = [&](const std::string& k, double d) { auto it = g.num.find(arch + "." + k); return it == g.num.end() ? d : it->second; };
    int nl = (int)num("block_count", 40) - (int)num("nextn_predict_layers", 0);
    e.ne = (int)num("embedding_length", 2048);
    e.nff = (int)num("expert_feed_forward_length", 512);
    e.nexp = (int)num("expert_count", 256);
    e.eps = (float)num("attention.layer_norm_rms_epsilon", 1e-6);
    float base = (float)num("rope.freq_base", 1e7);
    int ndims = (int)num("rope.dimension_count", 64);
    e.theta_scale = powf(base, -2.0f / (float)ndims);
    int fai = (int)num("full_attention_interval", 4);
    // the kernels are written for this exact shape; refuse anything else instead of computing garbage
    if (e.ne != 2048 || e.nff != 512 || e.nexp != 256 || (int)num("expert_used_count", 8) != 8 ||
        (int)num("attention.head_count", 16) != 16 || (int)num("attention.head_count_kv", 2) != 2 ||
        (int)num("attention.key_length", 256) != 256 || (int)num("ssm.state_size", 128) != 128 ||
        (int)num("ssm.group_count", 16) != 16 || (int)num("ssm.time_step_rank", 32) != 32 ||
        (int)num("ssm.inner_size", 4096) != 4096 || (int)num("ssm.conv_kernel", 4) != 4 || ndims != 64)
        FAIL("model shape differs from the 35B A3B layout this engine build supports");

    int ctx_max = (int)num("context_length", 262144);
    size_t freeb = 0, totb = 0;
    CKB(cudaMemGetInfo(&freeb, &totb));
    // per token of context: 10 attention layers x (K+V) x 2 heads x 256 x fp16, plus a float score per head
    int n_attn = 0; for (int i = 0; i < nl; ++i) if ((i + 1) % fai == 0) ++n_attn;
    const bool want_mtp = (int)num("nextn_predict_layers", 0) == 1 && !getenv("SPW_V1") &&
                          !(getenv("SPW_MTP") && atoi(getenv("SPW_MTP")) == 0);   // on when the file has the block; SPW_MTP=0 turns it off
    if (want_mtp) ++n_attn;                    // the MTP block keeps its own KV cache
    double per_tok = (double)n_attn * 2 * 2 * 256 * 2 + 16 * 4 + 16 * 256 * 4 / 64.0 + 16 * 8 / 64.0;
    double fixed = 1.8 * 1073741824.0;  // states, decode buffers, graphs, batched prefill buffers (~0.6 GiB)
    if ((double)freeb < (double)g.data_size + fixed) FAIL("not enough VRAM: need %.1f GiB for weights, %.1f GiB free",
                                                         g.data_size / 1073741824.0, freeb / 1073741824.0);
    int ctx_fit = (int)(((double)freeb - (double)g.data_size - fixed) / per_tok);
    int ctx = ctx_req > 0 ? ctx_req : std::min(ctx_fit, 131072);
    ctx = std::min(ctx, ctx_max);
    if (ctx > ctx_fit) FAIL("context %d does not fit; up to %d fits next to the weights", ctx, ctx_fit);
    ctx = std::max(256, ctx / 256 * 256);
    e.ctx = ctx;

    auto t0 = std::chrono::steady_clock::now();
    if (!load_weights(e)) return false;
    e.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int ty;
    e.embd = W(e, "token_embd.weight", &e.t_embd); if (!e.embd) return false;
    e.n_vocab = (int)g.t["token_embd.weight"].ne[1];
    if (!q8r(e, e.embd, &e.t_embd, 2048, e.n_vocab)) return false;
    if (e.t_embd != T_Q4K && e.t_embd != T_Q6K && e.t_embd != T_F32 && e.t_embd != T_Q8R) FAIL("token_embd type %d not supported", e.t_embd);
    e.out_norm = (const float*)W(e, "output_norm.weight"); if (!e.out_norm) return false;
    e.head = W(e, "output.weight", &e.t_head, false);
    if (!e.head) { e.head = e.embd; e.t_head = e.t_embd; }
    else if (!q8r(e, e.head, &e.t_head, 2048, e.n_vocab)) return false;
    if (!is_matrix_type(e.t_head)) FAIL("output type %d not supported", e.t_head);

    for (int il = 0; il < nl; ++il) {
        Layer l{}; std::string p = "blk." + std::to_string(il) + ".";
        l.recr = (il + 1) % fai != 0;
        l.attn_norm = (const float*)W(e, p + "attn_norm.weight");
        l.post_norm = (const float*)W(e, p + "post_attention_norm.weight");
        if (l.recr) {
            l.qkv = W(e, p + "attn_qkv.weight", &l.t_qkv); l.gate = W(e, p + "attn_gate.weight", &l.t_gate);
            l.beta = W(e, p + "ssm_beta.weight", &l.t_beta); l.alpha = W(e, p + "ssm_alpha.weight", &l.t_alpha);
            l.ssm_out = W(e, p + "ssm_out.weight", &l.t_ssm_out);
            l.conv_w = (const float*)W(e, p + "ssm_conv1d.weight", &ty); if (l.conv_w && ty != T_F32) FAIL("%sssm_conv1d must be F32", p.c_str());
            l.dt_bias = (const float*)W(e, p + "ssm_dt.bias"); l.ssm_a = (const float*)W(e, p + "ssm_a");
            l.ssm_norm = (const float*)W(e, p + "ssm_norm.weight");
            if (!l.qkv || !l.gate || !l.beta || !l.alpha || !l.ssm_out || !l.conv_w || !l.dt_bias || !l.ssm_a || !l.ssm_norm) return false;
            if (!q8r(e, l.qkv, &l.t_qkv, 2048, 8192) || !q8r(e, l.gate, &l.t_gate, 2048, 4096) || !q8r(e, l.beta, &l.t_beta, 2048, 32) ||
                !q8r(e, l.alpha, &l.t_alpha, 2048, 32) || !q8r(e, l.ssm_out, &l.t_ssm_out, 4096, 2048)) return false;
            for (int t : {l.t_qkv, l.t_gate, l.t_beta, l.t_alpha, l.t_ssm_out}) if (!is_matrix_type(t)) FAIL("%s: tensor type %d not supported", p.c_str(), t);
            CKB(cudaMalloc(&l.conv_s, 8192ull * 3 * 4)); CKB(cudaMalloc(&l.S, 32ull * 128 * 128 * 4));
        } else {
            l.q = W(e, p + "attn_q.weight", &l.t_q); l.k = W(e, p + "attn_k.weight", &l.t_k);
            l.v = W(e, p + "attn_v.weight", &l.t_v); l.o = W(e, p + "attn_output.weight", &l.t_o);
            l.qn = (const float*)W(e, p + "attn_q_norm.weight"); l.kn = (const float*)W(e, p + "attn_k_norm.weight");
            if (!l.q || !l.k || !l.v || !l.o || !l.qn || !l.kn) return false;
            if (!q8r(e, l.q, &l.t_q, 2048, 8192) || !q8r(e, l.k, &l.t_k, 2048, 512) || !q8r(e, l.v, &l.t_v, 2048, 512) ||
                !q8r(e, l.o, &l.t_o, 4096, 2048)) return false;
            for (int t : {l.t_q, l.t_k, l.t_v, l.t_o}) if (!is_matrix_type(t)) FAIL("%s: tensor type %d not supported", p.c_str(), t);
            CKB(cudaMalloc(&l.Kc, (size_t)ctx * 512 * 2)); CKB(cudaMalloc(&l.Vc, (size_t)ctx * 512 * 2));
        }
        l.router = (const float*)W(e, p + "ffn_gate_inp.weight", &ty); if (l.router && ty != T_F32) FAIL("router must be F32");
        l.gsh = (const float*)W(e, p + "ffn_gate_inp_shexp.weight");
        int tg, tu, tgs, tus, tds;
        l.wg = W(e, p + "ffn_gate_exps.weight", &tg); l.wu = W(e, p + "ffn_up_exps.weight", &tu);
        l.wd = W(e, p + "ffn_down_exps.weight", &l.t_wd);
        l.wgs = W(e, p + "ffn_gate_shexp.weight", &tgs); l.wus = W(e, p + "ffn_up_shexp.weight", &tus);
        l.wds = W(e, p + "ffn_down_shexp.weight", &tds);
        if (!l.attn_norm || !l.post_norm || !l.router || !l.gsh || !l.wg || !l.wu || !l.wd || !l.wgs || !l.wus || !l.wds) return false;
        if (!q8r(e, l.wgs, &tgs, 2048, 512) || !q8r(e, l.wus, &tus, 2048, 512) || !q8r(e, l.wds, &tds, 512, 2048)) return false;
        if (tg != T_Q4K || tu != T_Q4K || tgs != tus || (tgs != T_Q4K && tgs != T_Q8R))
            FAIL("%s: expert gate/up types unsupported (%d, %d, %d, %d)", p.c_str(), tg, tu, tgs, tus);
        if ((l.t_wd != T_Q4K && l.t_wd != T_Q6K) || (tds != l.t_wd && tds != T_Q8R)) FAIL("%s: expert down types unsupported (%d, %d)", p.c_str(), l.t_wd, tds);
        l.t_gs = tgs; l.t_ds = tds;
        e.L.push_back(l);
    }

    auto fa = [&](float** pp, size_t n) -> bool { CKB(cudaMalloc(pp, n * 4)); CKB(cudaMemset(*pp, 0, n * 4)); return true; };
    bool ok = fa(&e.xa, e.ne) && fa(&e.xb, e.ne) && fa(&e.xn, e.ne) && fa(&e.sx, 64) && fa(&e.big, 8192) && fa(&e.zb, 4096) &&
              fa(&e.cq, 8192) && fa(&e.bb, 32) && fa(&e.ab, 32) && fa(&e.kk, 512) && fa(&e.vv, 512) && fa(&e.qa, 4096) &&
              fa(&e.v2, 4096) && fa(&e.sx2, 128) && fa(&e.rl, 256) && fa(&e.wts, 16) && fa(&e.hb, 9 * 512) && fa(&e.hl, e.n_vocab) &&
              fa(&e.scr, (size_t)16 * ctx) && fa(&e.tv1, 256 * TOPK) && fa(&e.tv2, 16 * TOPK) && fa(&e.tv3, TOPK);
    if (!ok) return false;
    if (want_mtp && !mtp_load(e, nl)) return false;
    CKB(cudaMalloc(&e.sel, 64)); CKB(cudaMalloc(&e.counter, 64)); CKB(cudaMalloc(&e.part, 4 * 2048 * 4));
    if (getenv("SPW_NOSPLIT")) e.split = 0;
    if (getenv("SPW_V1")) e.tf = 0;
    if (!e.tf && e.n_q8r) FAIL("SPW_V1 decode path does not support Q8_0 tensors");
    { size_t nch = (size_t)(ctx + DCH - 1) / DCH; CKB(cudaMalloc(&e.dOp, nch * 16 * 256 * 4)); CKB(cudaMalloc(&e.dMp, nch * 16 * 4)); CKB(cudaMalloc(&e.dLp, nch * 16 * 4)); }
    CKB(cudaMalloc(&e.u2, 2048 * 4)); CKB(cudaMalloc(&e.sxr, 64 * 4)); CKB(cudaMalloc(&e.ssp, 64 * 4)); CKB(cudaMalloc(&e.gp, 64 * 4));
    { cudaDeviceProp pr; cudaGetDeviceProperties(&pr, e.dev); e.sms = pr.multiProcessorCount;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&e.occ_mv8, k_mv<8>, 256, 0);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&e.occ_gu, e.tf ? (const void*)k_gate_up2 : (const void*)k_gate_up, 256, 0);
      if (getenv("SPW_NOBAL")) { e.occ_mv8 = 1000; e.occ_gu = 1000; } } CKB(cudaMemset(e.counter, 0, 64)); CKB(cudaMalloc(&e.pos, 4)); CKB(cudaMalloc(&e.toks, (size_t)ctx * 4));
    CKB(cudaMalloc(&e.ti1, 256 * TOPK * 4)); CKB(cudaMalloc(&e.ti2, 16 * TOPK * 4)); CKB(cudaMalloc(&e.ti3, TOPK * 4));
    CKB(cudaMemset(e.toks, 0, (size_t)ctx * 4));
    CKB(cudaMallocHost(&e.h_tok, 4 * 4096)); CKB(cudaMallocHost(&e.h_pos, 64)); CKB(cudaMallocHost(&e.h_topv, TOPK * 4)); CKB(cudaMallocHost(&e.h_topi, TOPK * 4));

    // capture the two per-token graphs
    for (int which = 0; which < 2; ++which) {
        cudaGraph_t gr;
        CKB(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeThreadLocal));
        forward(e, which == 0);
        CKB(cudaStreamEndCapture(e.s, &gr));
        CKB(cudaGraphInstantiate(which == 0 ? &e.g_full : &e.g_body, gr, 0));
        cudaGraphDestroy(gr);
    }
    return true;
}

static int reset(Engine& e) {
    for (auto& l : e.L) if (l.recr) { CKI(cudaMemsetAsync(l.conv_s, 0, 8192ull * 3 * 4, e.s)); CKI(cudaMemsetAsync(l.S, 0, 32ull * 128 * 128 * 4, e.s)); }
    CKI(cudaMemsetAsync(e.pos, 0, 4, e.s));
    if (e.has_mtp) CKI(cudaMemsetAsync(e.mh, 0, 2048 * 4, e.s));
    CKI(cudaStreamSynchronize(e.s));
    e.hpos = 0;
    return 0;
}

// ================================================================== C API
SPW_API const char* spw_last_error() { return g_err.c_str(); }

SPW_API void* spw_open(const char* path, int ctx, int device) {
    Engine* e = new Engine();
    e->path = path;
    if (!gguf_read(path, e->g)) { delete e; return nullptr; }
    e->dev = device >= 0 ? device : pick_device();
    if (e->dev < 0) { g_err = "no CUDA device"; delete e; return nullptr; }
    if (cudaSetDevice(e->dev) != cudaSuccess) { g_err = "cudaSetDevice failed"; delete e; return nullptr; }
    cudaDeviceProp p; cudaGetDeviceProperties(&p, e->dev); e->devname = p.name;
    if (cudaStreamCreateWithFlags(&e->s, cudaStreamNonBlocking) != cudaSuccess) { g_err = "stream"; delete e; return nullptr; }
    if (!build(*e, ctx)) { cudaDeviceReset(); delete e; return nullptr; }
    if (reset(*e) != 0) { delete e; return nullptr; }
    return e;
}

SPW_API int spw_info(void* h, char* buf, int n) {
    Engine& e = *(Engine*)h;
    return snprintf(buf, n, "{\"device\":%d,\"device_name\":\"%s\",\"ctx\":%d,\"n_vocab\":%d,\"layers\":%d,\"weights_gib\":%.3f,\"load_s\":%.2f,\"pos\":%d}",
                    e.dev, e.devname.c_str(), e.ctx, e.n_vocab, (int)e.L.size(), e.weights_gib, e.load_s, e.hpos);
}
SPW_API int spw_reset(void* h) { Engine& e = *(Engine*)h; cudaSetDevice(e.dev); return reset(e); }
SPW_API int spw_pos(void* h) { return ((Engine*)h)->hpos; }

// Feed n tokens at the current position. The last one runs the output head when want_logits != 0.
// Runs of 16+ tokens that need no logits go through the batched prefill path; the rest replay the per-token graph.
SPW_API int spw_feed(void* h, const int* ids, int n, int want_logits) {
    Engine& e = *(Engine*)h;
    cudaSetDevice(e.dev);
    if (n <= 0) return 0;
    if (e.hpos + n > e.ctx) { g_err = "context full"; return -2; }
    for (int i = 0; i < n; ++i) if (ids[i] < 0 || ids[i] >= e.n_vocab) { g_err = "token id out of range"; return -3; }
    for (int off = 0; off < n; off += 4096) {
        int m = std::min(4096, n - off);
        CKI(cudaStreamSynchronize(e.s));
        memcpy(e.h_tok, ids + off, (size_t)m * 4);
        CKI(cudaMemcpyAsync(e.toks + e.hpos + off, e.h_tok, (size_t)m * 4, cudaMemcpyHostToDevice, e.s));
    }
    int nb = want_logits ? n - 1 : n, done = 0;
    if (e.batch && nb >= 4) {   // 4+: the batched path (split-K for few tokens) beats token-by-token
        if (!e.pf) e.pf = new PF();
        if (!pf_alloc(*e.pf)) return -1;
        while (done < nb) {
            int T = std::min(PF_MAX, nb - done);
            pf_chunk(e, *e.pf, e.hpos + done, T);
            done += T;
        }
        CKI(cudaGetLastError());
        CKI(cudaStreamSynchronize(e.s));
        e.h_pos[0] = e.hpos + done;
        CKI(cudaMemcpyAsync(e.pos, e.h_pos, 4, cudaMemcpyHostToDevice, e.s));
    }
    for (int i = done; i < n; ++i) {
        bool last = i == n - 1;
        CKI(cudaGraphLaunch(last && want_logits ? e.g_full : e.g_body, e.s));
    }
    e.htoks.resize(e.hpos); e.htoks.insert(e.htoks.end(), ids, ids + n);
    e.hpos += n;
    CKI(cudaStreamSynchronize(e.s));
    return 0;
}
SPW_API void spw_set_batch(void* h, int on) { ((Engine*)h)->batch = on; }
// Top candidates (descending logit) from the last spw_feed with want_logits.
SPW_API int spw_topk(void* h, float* vals, int* ids, int k) {
    Engine& e = *(Engine*)h;
    k = std::min(k, TOPK);
    CKI(cudaMemcpy(vals, e.tv3, k * 4, cudaMemcpyDeviceToHost));
    CKI(cudaMemcpy(ids, e.ti3, k * 4, cudaMemcpyDeviceToHost));
    return k;
}
// Full logits of the last spw_feed with want_logits (n_vocab floats).
SPW_API int spw_logits(void* h, float* out) {
    Engine& e = *(Engine*)h;
    CKI(cudaMemcpy(out, e.hl, (size_t)e.n_vocab * 4, cudaMemcpyDeviceToHost));
    return e.n_vocab;
}

struct SampleCfg { float temp, top_p, min_p; int top_k; uint64_t seed; };
static double rnd(Engine& e) { e.rng ^= e.rng << 13; e.rng ^= e.rng >> 7; e.rng ^= e.rng << 17; return (double)(e.rng >> 11) / 9007199254740992.0; }
static int sample(Engine& e, const float* v, const int* id, const SampleCfg& c) {
    if (c.temp <= 0.f || c.top_k == 1) return id[0];
    int k = c.top_k <= 0 ? TOPK : std::min(c.top_k, TOPK);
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
typedef int (*spw_token_cb)(int token, void* user);
#include "burst.inc"
// Generate up to n_max tokens after the prompt already fed (with want_logits). Stops on any of stop[0..n_stop).
// Calls cb(token) for each token (a nonzero return stops). Returns the number of tokens written to out.
SPW_API int spw_generate(void* h, int n_max, float temp, int top_k, float top_p, float min_p, unsigned long long seed,
                         const int* stop, int n_stop, int* out, spw_token_cb cb, void* user) {
    Engine& e = *(Engine*)h;
    cudaSetDevice(e.dev);
    if (seed) e.rng = seed * 0x9E3779B97F4A7C15ull | 1;
    SampleCfg c{temp, top_p, min_p, top_k, seed};
    if (e.spec) return generate_spec(e, n_max, c, stop, n_stop, out, cb, user);
    int n = 0;
    while (n < n_max) {
        CKI(cudaMemcpyAsync(e.h_topv, e.tv3, TOPK * 4, cudaMemcpyDeviceToHost, e.s));
        CKI(cudaMemcpyAsync(e.h_topi, e.ti3, TOPK * 4, cudaMemcpyDeviceToHost, e.s));
        CKI(cudaStreamSynchronize(e.s));
        int t = sample(e, e.h_topv, e.h_topi, c);
        out[n++] = t;
        bool stopped = false;
        for (int i = 0; i < n_stop; ++i) if (stop[i] == t) stopped = true;
        if (cb && cb(t, user)) stopped = true;
        if (stopped || n >= n_max) break;
        if (e.hpos + 1 > e.ctx) { g_err = "context full"; break; }
        e.h_tok[0] = t;
        CKI(cudaMemcpyAsync(e.toks + e.hpos, e.h_tok, 4, cudaMemcpyHostToDevice, e.s));
        CKI(cudaGraphLaunch(e.g_full, e.s));
        e.htoks.resize(e.hpos); e.htoks.push_back(t);
        e.hpos += 1;
    }
    return n;
}
// The token that will be fed next is out[n-1] from spw_generate: it has been sampled but not yet run through the model.
// Callers that continue a conversation feed it (or the template's end token) with spw_feed.


// Checkpoints: the recurrent layers' conv and delta-net states plus the position (about 63 MB, copied on the GPU).
// Attention needs nothing saved: its KV entries below the checkpoint position are untouched by later tokens, and
// entries at or above it are rewritten as the sequence is fed again after a restore.
static const size_t CK_PER_LAYER = 8192ull * 3 + 32ull * 128 * 128;
SPW_API int spw_checkpoint(void* h, int slot) {
    Engine& e = *(Engine*)h;
    if (slot < 0 || slot >= 4) { g_err = "bad slot"; return -1; }
    cudaSetDevice(e.dev);
    auto& c = e.ck[slot];
    size_t nrec = 0; for (auto& l : e.L) nrec += l.recr;
    if (!c.buf) CKI(cudaMalloc(&c.buf, (nrec * CK_PER_LAYER + 2048) * 4));
    size_t off = 0;
    for (auto& l : e.L) if (l.recr) {
        CKI(cudaMemcpyAsync(c.buf + off, l.conv_s, 8192ull * 3 * 4, cudaMemcpyDeviceToDevice, e.s));
        CKI(cudaMemcpyAsync(c.buf + off + 8192 * 3, l.S, 32ull * 128 * 128 * 4, cudaMemcpyDeviceToDevice, e.s));
        off += CK_PER_LAYER;
    }
    if (e.has_mtp) CKI(cudaMemcpyAsync(c.buf + off, e.mh, 2048 * 4, cudaMemcpyDeviceToDevice, e.s));
    CKI(cudaStreamSynchronize(e.s));
    c.pos = e.hpos;
    return 0;
}
SPW_API int spw_restore(void* h, int slot) {
    Engine& e = *(Engine*)h;
    if (slot < 0 || slot >= 4 || e.ck[slot].pos < 0) { g_err = "empty slot"; return -1; }
    cudaSetDevice(e.dev);
    auto& c = e.ck[slot];
    size_t off = 0;
    for (auto& l : e.L) if (l.recr) {
        CKI(cudaMemcpyAsync(l.conv_s, c.buf + off, 8192ull * 3 * 4, cudaMemcpyDeviceToDevice, e.s));
        CKI(cudaMemcpyAsync(l.S, c.buf + off + 8192 * 3, 32ull * 128 * 128 * 4, cudaMemcpyDeviceToDevice, e.s));
        off += CK_PER_LAYER;
    }
    if (e.has_mtp) CKI(cudaMemcpyAsync(e.mh, c.buf + off, 2048 * 4, cudaMemcpyDeviceToDevice, e.s));
    e.hpos = c.pos;
    e.h_tok[0] = c.pos;
    CKI(cudaMemcpyAsync(e.pos, e.h_tok, 4, cudaMemcpyHostToDevice, e.s));
    CKI(cudaStreamSynchronize(e.s));
    return 0;
}

SPW_API void spw_close(void* h) {
    Engine* e = (Engine*)h;
    if (!e) return;
    cudaSetDevice(e->dev);
    cudaDeviceSynchronize();
    for (auto& c : e->ck) if (c.buf) cudaFree(c.buf);
    cudaDeviceReset();
    delete e;
}

// ================================================================== standalone test / bench tool
#ifdef SPW_MAIN
static std::vector<int> parse_ids(const char* s) { std::vector<int> v; while (*s) { v.push_back(atoi(s)); while (*s && *s != ',') ++s; if (*s) ++s; } return v; }
int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: spillway_engine model.gguf [--ids 1,2,3] [--n 64] [--ctx N] [--device D] [--bench N] [--prefill N]\n"); return 1; }
    std::vector<int> ids = {9707}; int n = 32, ctx = 4096, device = -1, bench = 0, prefill = 0, burst = 0, spec = 0, mtp = 0;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ids") ids = parse_ids(argv[++i]); else if (a == "--n") n = atoi(argv[++i]);
        else if (a == "--ctx") ctx = atoi(argv[++i]); else if (a == "--device") device = atoi(argv[++i]);
        else if (a == "--bench") bench = atoi(argv[++i]); else if (a == "--prefill") prefill = atoi(argv[++i]);
        else if (a == "--burst") burst = atoi(argv[++i]); else if (a == "--spec") spec = atoi(argv[++i]);
        else if (a == "--mtp") mtp = atoi(argv[++i]);
    }
    void* h = spw_open(argv[1], ctx, device);
    if (!h) { printf("open failed: %s\n", spw_last_error()); return 1; }
    char info[512]; spw_info(h, info, sizeof info); printf("%s\n", info);
    if (prefill > 0) {
        std::vector<int> p(prefill); for (int i = 0; i < prefill; ++i) p[i] = 1000 + (i * 7919) % 100000;
        double s = 1e9;
        for (int rep = 0; rep < 6; ++rep) {          // best of 6: the first run pays for kernel loading
            spw_reset(h);
            auto t0 = std::chrono::steady_clock::now();
            spw_feed(h, p.data(), prefill, 1);
            s = std::min(s, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("prefill %d tokens: %.4f s, %.1f tok/s\n", prefill, s, prefill / s);
        spw_reset(h);
    }
    if (spw_feed(h, ids.data(), (int)ids.size(), 1) != 0) { printf("feed failed: %s\n", spw_last_error()); return 1; }
    std::vector<int> out(std::max(n, bench) + 1);
    float tv[8]; int ti[8]; spw_topk(h, tv, ti, 5);
    printf("top5 after prompt:"); for (int i = 0; i < 5; ++i) printf(" %d(%.3f)", ti[i], tv[i]); printf("\n");
    int got = spw_generate(h, n, 0.f, 1, 1.f, 0.f, 0, nullptr, 0, out.data(), nullptr, nullptr);
    printf("greedy:"); for (int i = 0; i < got; ++i) printf("%s%d", i ? "," : " ", out[i]); printf("\n");
    if (bench > 0) {
        for (int rep = 0; rep < 3; ++rep) {
            spw_reset(h); spw_feed(h, ids.data(), (int)ids.size(), 1);
            auto t0 = std::chrono::steady_clock::now();
            int g2 = spw_generate(h, bench, 0.f, 1, 1.f, 0.f, 0, nullptr, 0, out.data(), nullptr, nullptr);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("decode rep %d: %d tokens, %.3f ms/token, %.1f tok/s\n", rep, g2, 1000 * s / g2, g2 / s);
        }
    }
    if (burst > 0) {   // burst pass vs the per-token path: time per burst size and agreement with the greedy chain
        Engine& e = *(Engine*)h;
        if (!burst_alloc(e)) { printf("burst alloc failed: %s\n", spw_last_error()); return 1; }
        std::vector<int> ref(BURST_MAX + 2);
        spw_reset(h); spw_feed(h, ids.data(), (int)ids.size(), 1);
        int gr = spw_generate(h, BURST_MAX + 1, 0.f, 1, 1.f, 0.f, 0, nullptr, 0, ref.data(), nullptr, nullptr);
        spw_reset(h); spw_feed(h, ids.data(), (int)ids.size(), 1);
        for (int T : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64}) {
            if (T + 1 > gr) break;
            memcpy(e.h_tok, ref.data(), (size_t)T * 4);
            cudaMemcpyAsync(e.toks + e.hpos, e.h_tok, (size_t)T * 4, cudaMemcpyHostToDevice, e.s);
            double best = 1e9; int agree = 0;
            for (int rep = 0; rep < 4; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                if (burst_forward(e, T, 0, burst == 1) != 0) { printf("burst failed: %s\n", spw_last_error()); return 1; }
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                agree = 0; for (int i = 0; i < T; ++i) agree += e.bu->h_ti[i * TOPK] == ref[i + 1];
            }
            printf("burst T=%2d: %7.3f ms  %.3f ms/token  %5.0f tok/s  greedy agreement %d/%d\n", T, best * 1000, best * 1000 / T, T / best, agree, T);
        }
        // commit checks: a burst of 16 kept in part (7) or in full, then token-by-token must continue the same chain
        for (int keep : {7, 16}) {
            if (gr < 40) break;
            spw_reset(h); spw_feed(h, ids.data(), (int)ids.size(), 1);
            memcpy(e.h_tok, ref.data(), 16 * 4);
            cudaMemcpyAsync(e.toks + e.hpos, e.h_tok, 16 * 4, cudaMemcpyHostToDevice, e.s);
            if (burst_forward(e, 16, 0, true) != 0 || burst_commit(e, 16, keep) != 0) { printf("commit failed: %s\n", spw_last_error()); return 1; }
            e.htoks.insert(e.htoks.end(), ref.begin(), ref.begin() + keep);
            spw_feed(h, &ref[keep], 1, 1);
            std::vector<int> o2(24);
            int g3 = spw_generate(h, 20, 0.f, 1, 1.f, 0.f, 0, nullptr, 0, o2.data(), nullptr, nullptr), ok = 0;
            for (int i = 0; i < g3; ++i) ok += o2[i] == ref[keep + 1 + i];
            printf("commit %2d of 16, then token by token: %d/%d tokens match the plain chain\n", keep, ok, g3);
        }
    }
    if (spec > 0) {    // same greedy generation with and without copy drafts
        std::vector<int> a(n + 1), b2(n + 1);
        for (int mode = 0; mode < 2; ++mode) {
            spw_set_spec(h, mode, spec);
            spw_reset(h); spw_feed(h, ids.data(), (int)ids.size(), 1);
            auto t0 = std::chrono::steady_clock::now();
            int g2 = spw_generate(h, n, 0.f, 1, 1.f, 0.f, 0, nullptr, 0, mode ? b2.data() : a.data(), nullptr, nullptr);
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            long long st[4]; spw_spec_stats(h, st);
            int same = 0; if (mode) { while (same < g2 && a[same] == b2[same]) ++same; }
            printf("spec %d: %d tokens, %.1f tok/s", mode, g2, g2 / s);
            if (mode) printf("  bursts %lld drafted %lld accepted %lld plain %lld  identical to plain for %d/%d tokens", st[0], st[1], st[2], st[3], same, g2);
            printf("\n");
        }
    }
    if (mtp > 0) {     // MTP draft block: how often its drafts match the model's own greedy chain, by depth, and what a draft costs
        Engine& e = *(Engine*)h;
        if (!e.has_mtp) printf("no MTP block loaded (set SPW_MTP=1; the file needs nextn_predict_layers = 1)\n");
        else {
            mtp = std::min(mtp, 16);
            spw_set_batch(h, 0); spw_set_spec(h, 0, 0);
            spw_reset(h); spw_feed(h, ids.data(), (int)ids.size(), 1);
            std::vector<int> chain(n + 1), dr((size_t)n * mtp); std::vector<float> dv((size_t)n * mtp + 64);
            float tv[4]; int ti[4];
            spw_topk(h, tv, ti, 1); chain[0] = ti[0];
            double td = 0, tt = 0;
            for (int s = 0; s < n; ++s) {
                auto t0 = std::chrono::steady_clock::now();
                if (mtp_draft(e, chain[s], mtp, -1.f, &dr[(size_t)s * mtp], &dv[(size_t)s * mtp], nullptr) < 0) { printf("draft failed: %s\n", spw_last_error()); return 1; }
                td += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                t0 = std::chrono::steady_clock::now();
                spw_feed(h, &chain[s], 1, 1);
                tt += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                spw_topk(h, tv, ti, 1); chain[s + 1] = ti[0];
            }
            printf("mtp: %d steps, draft of %d tokens %.3f ms (%.3f ms per drafted token), trunk step with catch-up %.3f ms\n",
                   n, mtp, 1000 * td / n, 1000 * td / n / mtp, 1000 * tt / n);
            double mean = 0;
            for (int j = 0; j < mtp; ++j) {
                int hit = 0, pre = 0, tot = 0;
                for (int s = 0; s + 1 + j <= n; ++s) {
                    ++tot;
                    bool ok = dr[(size_t)s * mtp + j] == chain[s + 1 + j], all = true;
                    for (int q = 0; q <= j; ++q) all = all && dr[(size_t)s * mtp + q] == chain[s + 1 + q];
                    hit += ok; pre += all;
                }
                mean += tot ? (double)pre / tot : 0;
                printf("  depth %2d: matches %5.1f%%   whole draft so far accepted %5.1f%%\n", j + 1, 100.0 * hit / std::max(1, tot), 100.0 * pre / std::max(1, tot));
            }
            printf("  mean accepted draft tokens per draft of %d: %.2f\n", mtp, mean);
            // confidence: is a drafted token right, given the draft before it was right, by its top-1 minus top-2 logit
            const float edges[] = {0.25f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 5.f, 1e30f};
            int bn[8] = {0}, bh[8] = {0};
            for (int s = 0; s < n; ++s) for (int j = 0; j < mtp && s + 1 + j <= n; ++j) {
                bool pre = true;
                for (int q = 0; q < j; ++q) pre = pre && dr[(size_t)s * mtp + q] == chain[s + 1 + q];
                if (!pre) break;
                int b = 0; while (dv[(size_t)s * mtp + j] >= edges[b]) ++b;
                bn[b]++; bh[b] += dr[(size_t)s * mtp + j] == chain[s + 1 + j];
            }
            for (int b = 0; b < 8; ++b) printf("  margin < %-5.4g: %5d tokens, right %5.1f%%\n", edges[b] > 1e20f ? 99.f : edges[b], bn[b], 100.0 * bh[b] / std::max(1, bn[b]));
        }
    }
    spw_close(h);
    return 0;
}
#endif
