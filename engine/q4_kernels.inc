// qwen4exp engine, part 1: one matvec kernel for every weight format in the Qwen3.8 Flash Next file.
// Every format is read as rows of 32-weight sub-blocks straight from the GGUF bytes (no load-time conversion):
//   F32, Q8_0, Q6_K (dense), IQ4_NL (expert down), IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS (expert gate and up).
// Decode rules follow ggml-quants.c (dequantize_row_*); the codebooks come from ggml-common.h.
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "q4/ggml-common.h"

#define Q4_TB 8                                   // most tokens in one pass
#define Q4_ARENA ((size_t)4 << 20)                // bytes of per token work buffers; token t lives at + t * Q4_ARENA
#define Q4_XT(p, t) ((const float*)((const char*)(p) + (size_t)(t) * Q4_ARENA))
#define Q4_YT(p, t) ((float*)((char*)(p) + (size_t)(t) * Q4_ARENA))

enum { Q4T_F32 = 0, Q4T_Q8 = 8, Q4T_Q6K = 14, Q4T_IQ2XS = 17, Q4T_IQ3XXS = 18, Q4T_IQ4NL = 20, Q4T_IQ3S = 21, Q4T_IQ2S = 22, Q4T_Q8R = 100, Q4T_Q6A = 101 };

// bytes of one row with K weights
static size_t q4_row_bytes(int ty, int K) {
    switch (ty) {
        case Q4T_F32: return (size_t)K * 4;
        case Q4T_Q8: case Q4T_Q8R: return (size_t)K / 32 * 34;
        case Q4T_Q6K: return (size_t)K / 256 * 210;
        case Q4T_Q6A: return (size_t)K / 32 * 28;
        case Q4T_IQ2XS: return (size_t)K / 256 * 74;
        case Q4T_IQ3XXS: return (size_t)K / 256 * 98;
        case Q4T_IQ4NL: return (size_t)K / 32 * 18;
        case Q4T_IQ3S: return (size_t)K / 256 * 110;
        case Q4T_IQ2S: return (size_t)K / 256 * 82;
    }
    return 0;
}
__device__ __forceinline__ float q4_half(const uint8_t* p) {
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}
// 8 weights: magnitudes are the 8 bytes of g (low byte first), sign bit j set = negative
__device__ __forceinline__ float q4_dot8(uint64_t g, uint32_t signs, const float* x) {
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float m = (float)((g >> (8 * j)) & 255);
        a += ((signs >> j) & 1 ? -m : m) * x[j];
    }
    return a;
}
// dot of sub-block s (32 weights) of a row with x[0..32)
template <int TY> __device__ __forceinline__ float q4_sub_dot(const uint8_t* row, int s, const float* x) {
    float a = 0.f;
    if (TY == Q4T_F32) {
        const float* w = (const float*)row + s * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) a += w[j] * x[j];
        return a;
    }
    if (TY == Q4T_Q8) {
        const uint8_t* b = row + (size_t)s * 34;
        const int8_t* q = (const int8_t*)(b + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) a += (float)q[j] * x[j];
        return a * q4_half(b);
    }
    if (TY == Q4T_IQ4NL) {
        const uint8_t* b = row + (size_t)s * 18;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            a += (float)kvalues_iq4nl[b[2 + j] & 15] * x[j] + (float)kvalues_iq4nl[b[2 + j] >> 4] * x[j + 16];
        }
        return a * q4_half(b);
    }
    const int ib = s & 7;                                   // sub-block within the 256-weight block
    if (TY == Q4T_Q6K) {
        const uint8_t* b = row + (size_t)(s >> 3) * 210;
        const int hf = ib >> 2, qq = ib & 3;
        const uint8_t* ql = b + hf * 64 + (qq & 1 ? 32 : 0);
        const uint8_t* qh = b + 128 + hf * 32;
        const int8_t* sc = (const int8_t*)(b + 192 + hf * 8 + 2 * qq);
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            int q = ((qq >= 2 ? ql[l] >> 4 : ql[l] & 15) | (((qh[l] >> (2 * qq)) & 3) << 4)) - 32;
            if (l < 16) a0 += (float)q * x[l]; else a1 += (float)q * x[l];
        }
        return q4_half(b + 208) * ((float)sc[0] * a0 + (float)sc[1] * a1);
    }
    if (TY == Q4T_IQ3S) {
        const uint8_t* b = row + (size_t)(s >> 3) * 110;
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t qh = b[66 + ib];
        const uint8_t* sg = b + 74 + ib * 4;
        const uint8_t scb = b[106 + (ib >> 1)];
        const float db = q4_half(b) * (float)(1 + 2 * (ib & 1 ? scb >> 4 : scb & 15));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g = (uint64_t)iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)] |
                         ((uint64_t)iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)] << 32);
            a += q4_dot8(g, sg[l], x + 8 * l);
        }
        return a * db;
    }
    if (TY == Q4T_IQ3XXS) {
        const uint8_t* b = row + (size_t)(s >> 3) * 98;
        const uint8_t* qs = b + 2 + ib * 8;
        const uint8_t* ss = b + 66 + ib * 4;
        const uint32_t aux = ss[0] | (ss[1] << 8) | (ss[2] << 16) | ((uint32_t)ss[3] << 24);
        const float db = q4_half(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g = (uint64_t)iq3xxs_grid[qs[2 * l]] | ((uint64_t)iq3xxs_grid[qs[2 * l + 1]] << 32);
            a += q4_dot8(g, ksigns_iq2xs[(aux >> (7 * l)) & 127], x + 8 * l);
        }
        return a * db;
    }
    if (TY == Q4T_IQ2S) {
        const uint8_t* b = row + (size_t)(s >> 3) * 82;
        const uint8_t* qs = b + 2 + ib * 4;
        const uint8_t* sg = b + 34 + ib * 4;
        const uint32_t qh = b[66 + ib];
        const uint8_t scb = b[74 + ib];
        const float d = q4_half(b) * 0.25f;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            float v = q4_dot8(iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)], sg[l], x + 8 * l);
            if (l < 2) a0 += v; else a1 += v;
        }
        return d * ((0.5f + (float)(scb & 15)) * a0 + (0.5f + (float)(scb >> 4)) * a1);
    }
    {   // Q4T_IQ2XS
        const uint8_t* b = row + (size_t)(s >> 3) * 74;
        const uint8_t* qs = b + 2 + ib * 8;
        const uint8_t scb = b[66 + ib];
        const float d = q4_half(b) * 0.25f;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = qs[2 * l] | (qs[2 * l + 1] << 8);
            float v = q4_dot8(iq2xs_grid[q & 511], ksigns_iq2xs[q >> 9], x + 8 * l);
            if (l < 2) a0 += v; else a1 += v;
        }
        return d * ((0.5f + (float)(scb & 15)) * a0 + (0.5f + (float)(scb >> 4)) * a1);
    }
}
// y[r] = sum_k W[r][k] x[k]. One block of 128 threads per row; thread t takes sub-blocks t, t + 128, ...
template <int TY> __global__ void __launch_bounds__(128) k_q4_matvec(const uint8_t* W, size_t row_bytes, int n_sub, const float* x, float* y) {
    __shared__ float red[4];
    const uint8_t* row = W + (size_t)blockIdx.x * row_bytes;
    float a = 0.f;
    for (int s = threadIdx.x; s < n_sub; s += 128) a += q4_sub_dot<TY>(row, s, x + s * 32);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x == 0) y[blockIdx.x] = red[0] + red[1] + red[2] + red[3];
}
static void q4_matvec(cudaStream_t st, int ty, const uint8_t* W, int rows, int K, const float* x, float* y) {
    const size_t rb = q4_row_bytes(ty, K); const int ns = K / 32;
    switch (ty) {
        case Q4T_F32: k_q4_matvec<Q4T_F32><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_Q8: k_q4_matvec<Q4T_Q8><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_Q6K: k_q4_matvec<Q4T_Q6K><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_IQ2XS: k_q4_matvec<Q4T_IQ2XS><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_IQ3XXS: k_q4_matvec<Q4T_IQ3XXS><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_IQ4NL: k_q4_matvec<Q4T_IQ4NL><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_IQ3S: k_q4_matvec<Q4T_IQ3S><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
        case Q4T_IQ2S: k_q4_matvec<Q4T_IQ2S><<<rows, 128, 0, st>>>(W, rb, ns, x, y); break;
    }
}

// ---------------------------------------------------------------- warp-per-row matvec (the fast path)
// Q8R: a Q8_0 row rearranged at load into [K int8][K/32 fp16 scales] (same bytes), so weights load as aligned words.
__device__ __forceinline__ float q8r_sub(const uint8_t* row, int K, int s, const float* x) {
    const uint32_t* w = (const uint32_t*)(row + s * 32);
    const float4* xv = (const float4*)x;
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t v = w[i]; const float4 f = xv[i];
        a += (float)(int8_t)v * f.x + (float)(int8_t)(v >> 8) * f.y + (float)(int8_t)(v >> 16) * f.z + (float)(int8_t)(v >> 24) * f.w;
    }
    return a * __half2float(__ushort_as_half(*(const unsigned short*)(row + K + s * 2)));
}
__global__ void k_q8_to_q8r(uint8_t* W, int K) {             // in place, one block per row
    __shared__ uint8_t buf[13600];
    const int nbytes = K / 32 * 34;
    uint8_t* row = W + (size_t)blockIdx.x * nbytes;
    for (int i = threadIdx.x; i < nbytes; i += blockDim.x) buf[i] = row[i];
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += blockDim.x) row[i] = buf[(i >> 5) * 34 + 2 + (i & 31)];
    for (int j = threadIdx.x; j < K / 32; j += blockDim.x) { row[K + 2 * j] = buf[j * 34]; row[K + 2 * j + 1] = buf[j * 34 + 1]; }
}
template <int TY> __device__ __forceinline__ float q4_row_dot(const uint8_t* row, int n_sub, const float* x, int lane) {
    float a = 0.f;
    for (int s = lane; s < n_sub; s += 32)
        a += TY == Q4T_Q8R ? q8r_sub(row, n_sub * 32, s, x + s * 32) : q4_sub_dot<TY>(row, s, x + s * 32);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
// ---- dense matvec: wpr warps per row; Q8R and F32 are walked in chunks of 8 weights, the rest in 32 weight sub-blocks
__device__ __forceinline__ float q8r_dot8(const uint8_t* row, int K, int o, const float* x) {
    const uint32_t w0 = *(const uint32_t*)(row + o), w1 = *(const uint32_t*)(row + o + 4);
    const float4 a = *(const float4*)(x + o), b = *(const float4*)(x + o + 4);
    const float s = (float)(int8_t)w0 * a.x + (float)(int8_t)(w0 >> 8) * a.y + (float)(int8_t)(w0 >> 16) * a.z + (float)(int8_t)(w0 >> 24) * a.w
                  + (float)(int8_t)w1 * b.x + (float)(int8_t)(w1 >> 8) * b.y + (float)(int8_t)(w1 >> 16) * b.z + (float)(int8_t)(w1 >> 24) * b.w;
    return s * __half2float(__ushort_as_half(*(const unsigned short*)(row + K + (o >> 5) * 2)));
}
// Q6A: a Q6_K row as [n_sub x 16 B low nibbles][n_sub x 8 B high 2 bits][n_sub x (int8 scale, int8 scale, fp16 d)]
__global__ void k_q6k_to_q6a(const uint8_t* src, uint8_t* dst, int n_sub, int rows) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long long)rows * n_sub) return;
    const int r = (int)(i / n_sub), s = (int)(i % n_sub), ib = s & 7, hf = ib >> 2, qq = ib & 3;
    const uint8_t* b = src + (size_t)r * (n_sub / 8 * 210) + (size_t)(s >> 3) * 210;
    const uint8_t* ql = b + hf * 64 + (qq & 1 ? 32 : 0);
    const uint8_t* qh = b + 128 + hf * 32;
    uint8_t lo[32], hi[32];
    for (int l = 0; l < 32; ++l) { lo[l] = qq >= 2 ? ql[l] >> 4 : ql[l] & 15; hi[l] = (qh[l] >> (2 * qq)) & 3; }
    uint8_t* drow = dst + (size_t)r * n_sub * 28;
    for (int k = 0; k < 16; ++k) drow[s * 16 + k] = lo[2 * k] | (lo[2 * k + 1] << 4);
    for (int k = 0; k < 8; ++k) drow[n_sub * 16 + s * 8 + k] = hi[4 * k] | (hi[4 * k + 1] << 2) | (hi[4 * k + 2] << 4) | (hi[4 * k + 3] << 6);
    uint8_t* q = drow + n_sub * 24 + s * 4;
    q[0] = b[192 + hf * 8 + 2 * qq]; q[1] = b[193 + hf * 8 + 2 * qq]; q[2] = b[208]; q[3] = b[209];
}
#define Q6V(j) (float)((int)(((lo >> (4 * (j))) & 15) | (((hi >> (2 * (j))) & 3) << 4)) - 32)
__device__ __forceinline__ float q6a_word(uint32_t lo, uint32_t hi, const float4* xv) {
    const float4 f0 = xv[0], f1 = xv[1];
    return Q6V(0) * f0.x + Q6V(1) * f0.y + Q6V(2) * f0.z + Q6V(3) * f0.w + Q6V(4) * f1.x + Q6V(5) * f1.y + Q6V(6) * f1.z + Q6V(7) * f1.w;
}
__device__ __forceinline__ float q6a_sub(const uint8_t* row, int n_sub, int s, const float* x) {
    const uint4 lo = *(const uint4*)(row + s * 16);
    const unsigned long long hi = *(const unsigned long long*)(row + n_sub * 16 + s * 8);
    const uint32_t sc = *(const uint32_t*)(row + n_sub * 24 + s * 4);
    const float4* xv = (const float4*)x;
    const float a0 = q6a_word(lo.x, (uint32_t)hi & 0xffff, xv) + q6a_word(lo.y, (uint32_t)(hi >> 16) & 0xffff, xv + 2);
    const float a1 = q6a_word(lo.z, (uint32_t)(hi >> 32) & 0xffff, xv + 4) + q6a_word(lo.w, (uint32_t)(hi >> 48), xv + 6);
    return __half2float(__ushort_as_half((unsigned short)(sc >> 16))) * ((float)(int8_t)sc * a0 + (float)(int8_t)(sc >> 8) * a1);
}
// Q6A sub-block s of a row against T token vectors: weights decoded once
__device__ __forceinline__ void q6a_sub_b(const uint8_t* row, int n_sub, int s, const float* x, int T, float* a) {
    const uint4 lo4 = *(const uint4*)(row + s * 16);
    const unsigned long long hi8 = *(const unsigned long long*)(row + n_sub * 16 + s * 8);
    const uint32_t sc = *(const uint32_t*)(row + n_sub * 24 + s * 4);
    const float d = __half2float(__ushort_as_half((unsigned short)(sc >> 16))), s0 = d * (float)(int8_t)sc, s1 = d * (float)(int8_t)(sc >> 8);
    const uint32_t lw[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
    float q[32];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = lw[k], hi = (uint32_t)(hi8 >> (16 * k)) & 0xffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[8 * k + j] = Q6V(j);
    }
    for (int t = 0; t < T; ++t) {
        const float4* xv = (const float4*)(Q4_XT(x, t) + s * 32);
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float4 f = xv[i]; a0 += q[4 * i] * f.x + q[4 * i + 1] * f.y + q[4 * i + 2] * f.z + q[4 * i + 3] * f.w; }
#pragma unroll
        for (int i = 4; i < 8; ++i) { const float4 f = xv[i]; a1 += q[4 * i] * f.x + q[4 * i + 1] * f.y + q[4 * i + 2] * f.z + q[4 * i + 3] * f.w; }
        a[t] += s0 * a0 + s1 * a1;
    }
}
// part of a row (chunks first, first + stride, ...) against T token vectors; a[t] += partial dot
template <int TY> __device__ __forceinline__ void q4_part(const uint8_t* row, int K, const float* x, int first, int stride, int T, float* a) {
    if (TY == Q4T_Q8R) {
        for (int c = first; c < K / 8; c += stride) {
            const int o = c * 8;
            const uint32_t w0 = *(const uint32_t*)(row + o), w1 = *(const uint32_t*)(row + o + 4);
            const float sc = __half2float(__ushort_as_half(*(const unsigned short*)(row + K + (o >> 5) * 2)));
            const float q0 = (float)(int8_t)w0, q1 = (float)(int8_t)(w0 >> 8), q2 = (float)(int8_t)(w0 >> 16), q3 = (float)(int8_t)(w0 >> 24);
            const float q4 = (float)(int8_t)w1, q5 = (float)(int8_t)(w1 >> 8), q6 = (float)(int8_t)(w1 >> 16), q7 = (float)(int8_t)(w1 >> 24);
            for (int t = 0; t < T; ++t) {
                const float* xt = Q4_XT(x, t) + o;
                const float4 u = *(const float4*)xt, v = *(const float4*)(xt + 4);
                a[t] += sc * (q0 * u.x + q1 * u.y + q2 * u.z + q3 * u.w + q4 * v.x + q5 * v.y + q6 * v.z + q7 * v.w);
            }
        }
    } else if (TY == Q4T_F32) {
        const float4* w = (const float4*)row;
        for (int c = first; c < K / 8; c += stride) {
            const float4 w0 = w[2 * c], w1 = w[2 * c + 1];
            for (int t = 0; t < T; ++t) {
                const float4* xv = (const float4*)Q4_XT(x, t);
                const float4 x0 = xv[2 * c], x1 = xv[2 * c + 1];
                a[t] += w0.x * x0.x + w0.y * x0.y + w0.z * x0.z + w0.w * x0.w + w1.x * x1.x + w1.y * x1.y + w1.z * x1.z + w1.w * x1.w;
            }
        }
    } else if (TY == Q4T_Q6A) {
        for (int s = first; s < K / 32; s += stride) q6a_sub_b(row, K / 32, s, x, T, a);
    } else {
        for (int s = first; s < K / 32; s += stride) for (int t = 0; t < T; ++t) a[t] += q4_sub_dot<TY>(row, s, Q4_XT(x, t) + s * 32);
    }
}
// y_t[r] = W[r] . x_t for the T tokens of the pass; wpr warps per row
template <int TY, int TM> __global__ void __launch_bounds__(1024) k_q4_mvx(const uint8_t* W, size_t row_bytes, int K, int rows, int wpr, const float* x, float* y, int T, const int* gd) { if (gd[2]) return;
    const int TT = TM == 1 ? 1 : T;
    __shared__ float red[TM * 32];
    const int wi = threadIdx.x >> 5, lane = threadIdx.x & 31, rpb = (blockDim.x >> 5) / wpr;
    const int r = blockIdx.x * rpb + wi / wpr, p = wi % wpr;
    float a[TM];
    for (int t = 0; t < TM; ++t) a[t] = 0.f;
    if (r < rows) q4_part<TY>(W + (size_t)r * row_bytes, K, x, p * 32 + lane, wpr * 32, TT, a);
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
    }
    if (wpr == 1) { if (lane == 0 && r < rows) for (int t = 0; t < TT; ++t) Q4_YT(y, t)[r] = a[t]; return; }
    if (lane == 0) for (int t = 0; t < TT; ++t) red[t * 32 + wi] = a[t];
    __syncthreads();
    if (lane == 0 && p == 0 && r < rows) for (int t = 0; t < TT; ++t) { float s = 0.f; for (int i = 0; i < wpr; ++i) s += red[t * 32 + wi + i]; Q4_YT(y, t)[r] = s; }
}
// short rows: L lanes per row (L = 8 or 16), so a warp covers 32 / L rows
template <int TY, int TM> __global__ void __launch_bounds__(256) k_q4_mvs(const uint8_t* W, size_t row_bytes, int K, int rows, int L, const float* x, float* y, int T, const int* gd) { if (gd[2]) return;
    const int TT = TM == 1 ? 1 : T;
    const int i = blockIdx.x * 256 + threadIdx.x, r = i / L, l = i % L;
    float a[TM];
    for (int t = 0; t < TM; ++t) a[t] = 0.f;
    if (r < rows) q4_part<TY>(W + (size_t)r * row_bytes, K, x, l, L, TT, a);
    for (int t = 0; t < TT; ++t) {
        for (int o = L >> 1; o > 0; o >>= 1) a[t] += __shfl_xor_sync(0xffffffffu, a[t], o);
        if (l == 0 && r < rows) Q4_YT(y, t)[r] = a[t];
    }
}
static int q4_small_L = 8;
static void q4_mvw(cudaStream_t st, int ty, const uint8_t* W, int rows, int K, const float* x, float* y, int T, const int* gd) {
    const size_t rb = q4_row_bytes(ty, K);
    const int C = K / ((ty == Q4T_Q8R || ty == Q4T_F32) ? 8 : 32);
    int wpr = 1;
    while (wpr < 32 && wpr * 32 < C && (long long)rows * wpr * 2 <= 12000) wpr *= 2;
    if (wpr == 1 && C <= 64 && q4_small_L < 32 && (ty == Q4T_Q8R || ty == Q4T_F32)) {
        const int L = q4_small_L, g = (int)(((long long)rows * L + 255) / 256);
        if (ty == Q4T_Q8R) if (T == 1) k_q4_mvs<Q4T_Q8R, 1><<<g, 256, 0, st>>>(W, rb, K, rows, L, x, y, T, gd); else k_q4_mvs<Q4T_Q8R, Q4_TB><<<g, 256, 0, st>>>(W, rb, K, rows, L, x, y, T, gd);
        else if (T == 1) k_q4_mvs<Q4T_F32, 1><<<g, 256, 0, st>>>(W, rb, K, rows, L, x, y, T, gd); else k_q4_mvs<Q4T_F32, Q4_TB><<<g, 256, 0, st>>>(W, rb, K, rows, L, x, y, T, gd);
        return;
    }
    const int rpb = wpr >= 8 ? 1 : 8 / wpr, bt = 32 * wpr * rpb, g = (rows + rpb - 1) / rpb;
    switch (ty) {
        case Q4T_F32: if (T == 1) k_q4_mvx<Q4T_F32, 1><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); else k_q4_mvx<Q4T_F32, Q4_TB><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); break;
        case Q4T_Q8: if (T == 1) k_q4_mvx<Q4T_Q8, 1><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); else k_q4_mvx<Q4T_Q8, Q4_TB><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); break;
        case Q4T_Q8R: if (T == 1) k_q4_mvx<Q4T_Q8R, 1><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); else k_q4_mvx<Q4T_Q8R, Q4_TB><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); break;
        case Q4T_Q6K: if (T == 1) k_q4_mvx<Q4T_Q6K, 1><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); else k_q4_mvx<Q4T_Q6K, Q4_TB><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); break;
        case Q4T_Q6A: if (T == 1) k_q4_mvx<Q4T_Q6A, 1><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); else k_q4_mvx<Q4T_Q6A, Q4_TB><<<g, bt, 0, st>>>(W, rb, K, rows, wpr, x, y, T, gd); break;
        default: printf("dense type %d not supported\n", ty); exit(1);
    }
}

// ---- N4: the expert format inside the cache. Row = [n_sub x 16 bytes of 4 bit codes][n_sub x (fp16 d, scale step byte, pad)].
// weight = d * (A + B * step) * T[code]; the step byte holds one 4 bit step per 16 weights; T, A and B depend on the source type.
// mode 0: table (four words of four int8); mode 1: a2 * n + b2 with n the signed code; mode 2: mode 1 plus +2 at n = 7, -2 at n = -8
struct N4P { uint32_t t0, t1, t2, t3; float A, B, a2, b2; int mode; };
__device__ __forceinline__ float n4_t32(uint32_t c, const N4P& P) {
    const uint32_t w = (c & 8) ? ((c & 4) ? P.t3 : P.t2) : ((c & 4) ? P.t1 : P.t0);
    return (float)(int8_t)(w >> ((c & 3) * 8));
}
#define N4S(j) (float)(((int)(w << (28 - 4 * (j)))) >> 28)
#define N4E(j, xj) ((((w >> (4 * (j))) & 15) == 7) ? (xj) : (((w >> (4 * (j))) & 15) == 8) ? -(xj) : 0.f)
template <int MODE> __device__ __forceinline__ float n4_word(uint32_t w, const float4* xv, const N4P& P) {
    const float4 f0 = xv[0], f1 = xv[1];
    if (MODE == 0)
        return n4_t32(w & 15, P) * f0.x + n4_t32((w >> 4) & 15, P) * f0.y + n4_t32((w >> 8) & 15, P) * f0.z + n4_t32((w >> 12) & 15, P) * f0.w +
               n4_t32((w >> 16) & 15, P) * f1.x + n4_t32((w >> 20) & 15, P) * f1.y + n4_t32((w >> 24) & 15, P) * f1.z + n4_t32(w >> 28, P) * f1.w;
    const float a = N4S(0) * f0.x + N4S(1) * f0.y + N4S(2) * f0.z + N4S(3) * f0.w + N4S(4) * f1.x + N4S(5) * f1.y + N4S(6) * f1.z + N4S(7) * f1.w;
    const float sx = (f0.x + f0.y) + (f0.z + f0.w) + (f1.x + f1.y) + (f1.z + f1.w);
    float r = P.a2 * a + P.b2 * sx;
    if (MODE == 2) r += 2.f * (N4E(0, f0.x) + N4E(1, f0.y) + N4E(2, f0.z) + N4E(3, f0.w) + N4E(4, f1.x) + N4E(5, f1.y) + N4E(6, f1.z) + N4E(7, f1.w));
    return r;
}
template <int MODE> __device__ __forceinline__ float n4_sub(const uint8_t* row, int n_sub, int s, const float* x, const N4P& P) {
    const uint4 w = *(const uint4*)(row + s * 16);
    const uint32_t sc = *(const uint32_t*)(row + n_sub * 16 + s * 4);
    const float4* xv = (const float4*)x;
    const float d = __half2float(__ushort_as_half((unsigned short)sc));
    const float a0 = n4_word<MODE>(w.x, xv, P) + n4_word<MODE>(w.y, xv + 2, P);
    const float a1 = n4_word<MODE>(w.z, xv + 4, P) + n4_word<MODE>(w.w, xv + 6, P);
    return d * ((P.A + P.B * (float)((sc >> 16) & 15)) * a0 + (P.A + P.B * (float)((sc >> 20) & 15)) * a1);
}
static uint32_t n4_pack(const int* v) { uint32_t r = 0; for (int i = 0; i < 4; ++i) r |= (uint32_t)(uint8_t)(int8_t)v[i] << (8 * i); return r; }
static N4P n4_params(int ty) {
    int tb[16] = {0}; N4P P; P.A = 1.f; P.B = 0.f; P.a2 = P.b2 = 0.f; P.mode = 0;
    if (ty == Q4T_IQ4NL) { for (int i = 0; i < 16; ++i) tb[i] = kvalues_iq4nl[i]; }
    else if (ty == Q4T_IQ2XS || ty == Q4T_IQ2S) { tb[0] = 8; tb[1] = 25; tb[2] = 43; for (int i = 0; i < 8; ++i) tb[8 + i] = -tb[i]; P.A = 0.125f; P.B = 0.25f; }
    else if (ty == Q4T_IQ3XXS) { P.mode = 2; P.a2 = 8.f; P.b2 = 4.f; P.A = 0.25f; P.B = 0.5f; }
    else { P.mode = 1; P.a2 = 2.f; P.b2 = 1.f; P.A = 1.f; P.B = 2.f; }                              // IQ3_S
    P.t0 = n4_pack(tb); P.t1 = n4_pack(tb + 4); P.t2 = n4_pack(tb + 8); P.t3 = n4_pack(tb + 12);
    return P;
}
// the codebooks must only hold the magnitudes the codes can express
static bool n4_check_tables() {
    for (int i = 0; i < 512; ++i) for (int j = 0; j < 8; ++j) { int v = (iq2xs_grid[i] >> (8 * j)) & 255; if (v != 8 && v != 25 && v != 43) return false; }
    for (int i = 0; i < 1024; ++i) for (int j = 0; j < 8; ++j) { int v = (iq2s_grid[i] >> (8 * j)) & 255; if (v != 8 && v != 25 && v != 43) return false; }
    for (int i = 0; i < 256; ++i) for (int j = 0; j < 4; ++j) { int v = (iq3xxs_grid[i] >> (8 * j)) & 255; if (v != (v >> 3 == 7 ? 62 : 4 + 8 * (v >> 3)) || v > 62) return false; }
    for (int i = 0; i < 512; ++i) for (int j = 0; j < 4; ++j) { int v = (iq3s_grid[i] >> (8 * j)) & 255; if (!(v & 1) || v > 15) return false; }
    return true;
}
// raw GGUF rows -> N4 rows, one thread per sub-block
template <int TY> __global__ void k_to_n4(const uint8_t* src, size_t rb, uint8_t* dst, int n_sub, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_sub) return;
    const int r = i / n_sub, s = i % n_sub, ib = s & 7;
    const uint8_t* row = src + (size_t)r * rb;
    uint8_t* drow = dst + (size_t)r * n_sub * 20;
    uint8_t c[32], d0, d1, ls = 0;
    if (TY == Q4T_IQ4NL) {
        const uint8_t* b = row + (size_t)s * 18;
        d0 = b[0]; d1 = b[1];
        for (int j = 0; j < 16; ++j) { c[j] = b[2 + j] & 15; c[j + 16] = b[2 + j] >> 4; }
    } else {
        const uint8_t* b = row + (size_t)(s >> 3) * (TY == Q4T_IQ2XS ? 74 : TY == Q4T_IQ2S ? 82 : TY == Q4T_IQ3XXS ? 98 : 110);
        d0 = b[0]; d1 = b[1];
        uint32_t aux = 0;
        if (TY == Q4T_IQ2XS) ls = b[66 + ib];
        else if (TY == Q4T_IQ2S) ls = b[74 + ib];
        else if (TY == Q4T_IQ3XXS) { const uint8_t* ss = b + 66 + ib * 4; aux = ss[0] | (ss[1] << 8) | (ss[2] << 16) | ((uint32_t)ss[3] << 24); ls = (uint8_t)((aux >> 28) * 17); }
        else { const uint8_t scb = b[106 + (ib >> 1)]; ls = (uint8_t)((ib & 1 ? scb >> 4 : scb & 15) * 17); }
        for (int l = 0; l < 4; ++l) {
            uint64_t g; uint32_t sg;
            if (TY == Q4T_IQ2XS) { const uint8_t* qs = b + 2 + ib * 8; const uint32_t q = qs[2 * l] | (qs[2 * l + 1] << 8); g = iq2xs_grid[q & 511]; sg = ksigns_iq2xs[q >> 9]; }
            else if (TY == Q4T_IQ2S) { const uint32_t qh = b[66 + ib]; g = iq2s_grid[b[2 + ib * 4 + l] | ((qh << (8 - 2 * l)) & 0x300)]; sg = b[34 + ib * 4 + l]; }
            else if (TY == Q4T_IQ3XXS) { const uint8_t* qs = b + 2 + ib * 8; g = (uint64_t)iq3xxs_grid[qs[2 * l]] | ((uint64_t)iq3xxs_grid[qs[2 * l + 1]] << 32); sg = ksigns_iq2xs[(aux >> (7 * l)) & 127]; }
            else { const uint8_t* qs = b + 2 + ib * 8; const uint32_t qh = b[66 + ib];
                   g = (uint64_t)iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)] | ((uint64_t)iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)] << 32); sg = b[74 + ib * 4 + l]; }
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = (uint32_t)(g >> (8 * j)) & 255;
                const uint32_t mi = (TY == Q4T_IQ2XS || TY == Q4T_IQ2S) ? (v > 30 ? 2 : v > 10 ? 1 : 0) : TY == Q4T_IQ3XXS ? v >> 3 : v >> 1;
                const uint32_t neg = (sg >> j) & 1;                         // IQ3 types: signed code n (weight a * n + b); others: sign bit + index
                c[8 * l + j] = (TY == Q4T_IQ3S || TY == Q4T_IQ3XXS) ? (uint8_t)((neg ? ~mi : mi) & 15) : (uint8_t)(mi | (neg << 3));
            }
        }
    }
    for (int k = 0; k < 16; ++k) drow[s * 16 + k] = c[2 * k] | (c[2 * k + 1] << 4);
    uint8_t* sc = drow + n_sub * 16 + s * 4;
    sc[0] = d0; sc[1] = d1; sc[2] = ls; sc[3] = 0;
}
static void q4_to_n4(cudaStream_t st, int ty, const uint8_t* src, uint8_t* dst, int rows, int K) {
    const size_t rb = q4_row_bytes(ty, K); const int ns = K / 32, g = (rows * ns + 255) / 256;
    switch (ty) {
        case Q4T_IQ2XS: k_to_n4<Q4T_IQ2XS><<<g, 256, 0, st>>>(src, rb, dst, ns, rows); break;
        case Q4T_IQ2S: k_to_n4<Q4T_IQ2S><<<g, 256, 0, st>>>(src, rb, dst, ns, rows); break;
        case Q4T_IQ3XXS: k_to_n4<Q4T_IQ3XXS><<<g, 256, 0, st>>>(src, rb, dst, ns, rows); break;
        case Q4T_IQ3S: k_to_n4<Q4T_IQ3S><<<g, 256, 0, st>>>(src, rb, dst, ns, rows); break;
        case Q4T_IQ4NL: k_to_n4<Q4T_IQ4NL><<<g, 256, 0, st>>>(src, rb, dst, ns, rows); break;
        default: printf("expert type %d not supported\n", ty); exit(1);
    }
}
