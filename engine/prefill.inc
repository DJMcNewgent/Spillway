// ================================================================== batched prefill
// A chunk of T prompt tokens (T <= PF_MAX) goes through each layer together:
//   projections and experts as tensor-core GEMMs that dequantize Q4_K / Q6_K / F32 weight tiles to fp16 in shared memory,
//   MoE as grouped GEMMs over the tokens routed to each expert, the gated delta net as a sequential scan per head with
//   the state held in registers, and causal attention as a tiled kernel over the fp16 KV cache.
#include <mma.h>
static const int PF_MAX = 2048;
static int g_bt_force = 0;         // burst decode: token tile for the next dense GEMM (0 = automatic)
static const int* g_emap = nullptr; // grouped GEMMs: expert order with the active ones first
static int g_zgrid = 0;            // ... and how many expert slots to launch (an upper bound on active experts)
static const int* g_tiles = nullptr; // grouped GEMMs: list of (expert, token tile) pairs that hold tokens
static int g_ntiles = 0;           // ... and an upper bound on its length
static float* g_yp = nullptr;      // split-K partial buffer (set while a chunk is being run)
static const size_t YP_FLOATS = 8ull * 64 * 8192 + 4096;
struct GemmArgs {
    const uint8_t* W; int ty; int NB; int N; size_t wexp;   // weights; wexp = bytes per expert for grouped GEMMs
    const __half* X; int ldx; const int* gidx; int gdiv;    // activations; gathered rows X[gidx[i] / gdiv]
    int T; const int* goff; const int* gcnt;                // rows; grouped: per-expert base offset and count
    float* Y; int ldy; const float* add;                    // Y[row][n] = sum + add[row][n] (add uses ldy)
    const uint8_t* W2; float* Y2;                          // optional second matrix (same shape) on the same activations
    const int* emap;                                       // grouped: blockIdx.z -> expert (active experts first)
    int nsl; float* YP; size_t pstride;                    // split-K: blockIdx.y = K slice, partials to YP[slice]
    const int* tlist;                                      // grouped: blockIdx.z -> expert | tile << 16 (-1 = unused slot)
};
// Per-thread raw weight bytes for one 64-wide K step (thread owns row r = tid/4, part p = tid%4 -> 16 weights).
template <int TY> struct WRaw;
template <> struct WRaw<T_Q4K> {
    uint2 q; uint32_t dm, s0, s1, s2;
    __device__ __forceinline__ void load(const uint8_t* row, int kq, int p, int) {
        const uint8_t* blk = row + (size_t)(kq >> 2) * 144;
        const uint4 hv = *(const uint4*)blk;            // d, dmin and the 12 scale bytes in one load
        dm = hv.x; s0 = hv.y; s1 = hv.z; s2 = hv.w;
        q = *(const uint2*)(blk + 16 + (kq & 3) * 32 + p * 8);
    }
    __device__ __forceinline__ void conv(int kq, __half* lo, __half* hi) const {
        uint8_t sb[12];
#pragma unroll
        for (int i = 0; i < 4; ++i) { sb[i] = (s0 >> (8 * i)) & 255; sb[4 + i] = (s1 >> (8 * i)) & 255; sb[8 + i] = (s2 >> (8 * i)) & 255; }
        int c = kq & 3, sc0, m0, sc1, m1;
        q4k_sm(sb, 2 * c, sc0, m0);
        q4k_sm(sb, 2 * c + 1, sc1, m1);
        float d = __half2float(__ushort_as_half((unsigned short)(dm & 0xFFFFu)));
        float dmn = __half2float(__ushort_as_half((unsigned short)(dm >> 16)));
        float a0 = d * sc0, b0 = dmn * m0, a1 = d * sc1, b1 = dmn * m1;
        const uint8_t* qb = (const uint8_t*)&q;
#pragma unroll
        for (int i = 0; i < 8; ++i) { lo[i] = __float2half(a0 * (qb[i] & 15) - b0); hi[i] = __float2half(a1 * (qb[i] >> 4) - b1); }
    }
};
template <> struct WRaw<T_Q6K> {
    uint8_t A[8], B[8], H[8]; int8_t c1, c2; unsigned short d;
    __device__ __forceinline__ void load(const uint8_t* row, int kq, int p, int) {
        const uint8_t* blk = row + (size_t)(kq >> 2) * 210;
        int qq = kq & 3, hf = qq >> 1, up = qq & 1, l0 = p * 8;
        const uint8_t* ql = blk + hf * 64;
        const uint8_t* qh = blk + 128 + hf * 32;
        const int8_t* sc = (const int8_t*)(blk + 192 + hf * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) { A[i] = ql[l0 + i]; B[i] = ql[l0 + 32 + i]; H[i] = qh[l0 + i]; }
        int is = l0 >> 4;
        c1 = sc[is + (up ? 4 : 0)]; c2 = sc[is + (up ? 6 : 2)];
        d = (unsigned short)blk[208] | ((unsigned short)blk[209] << 8);
    }
    __device__ __forceinline__ void conv(int kq, __half* lo, __half* hi) const {
        int up = kq & 1;
        float dd = __half2float(__ushort_as_half(d));
        float f1 = dd * c1, f2 = dd * c2;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int v1 = up ? ((A[i] >> 4) | (((H[i] >> 4) & 3) << 4)) - 32 : ((A[i] & 0xF) | ((H[i] & 3) << 4)) - 32;
            int v2 = up ? ((B[i] >> 4) | (((H[i] >> 6) & 3) << 4)) - 32 : ((B[i] & 0xF) | (((H[i] >> 2) & 3) << 4)) - 32;
            lo[i] = __float2half(f1 * v1);
            hi[i] = __float2half(f2 * v2);
        }
    }
};
template <> struct WRaw<T_F32> {
    float4 a0, a1, b0, b1;
    __device__ __forceinline__ void load(const uint8_t* row, int kq, int p, int) {
        const float4* src = (const float4*)((const float*)row + kq * 64);
        a0 = src[p * 2]; a1 = src[p * 2 + 1]; b0 = src[8 + p * 2]; b1 = src[8 + p * 2 + 1];
    }
    __device__ __forceinline__ void conv(int, __half* lo, __half* hi) const {
        float l[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, h[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) { lo[i] = __float2half(l[i]); hi[i] = __float2half(h[i]); }
    }
};
template <> struct WRaw<T_Q8R> {
    uint2 lo8, hi8; uint32_t sc;
    __device__ __forceinline__ void load(const uint8_t* row, int kq, int p, int NB) {
        lo8 = *(const uint2*)(row + kq * 64 + p * 8);
        hi8 = *(const uint2*)(row + kq * 64 + 32 + p * 8);
        sc = *(const uint32_t*)(row + NB * 256 + kq * 4);
    }
    __device__ __forceinline__ void conv(int, __half* lo, __half* hi) const {
        float s0 = __half2float(__ushort_as_half((unsigned short)(sc & 0xFFFFu)));
        float s1 = __half2float(__ushort_as_half((unsigned short)(sc >> 16)));
        const int8_t* a = (const int8_t*)&lo8; const int8_t* b = (const int8_t*)&hi8;
#pragma unroll
        for (int i = 0; i < 8; ++i) { lo[i] = __float2half(s0 * (float)a[i]); hi[i] = __float2half(s1 * (float)b[i]); }
    }
};
// Y[t][n] = sum_k X[t][k] * W[n][k]. Block: 64 weight rows x BT tokens; K in steps of 64*KQ (KQ quarters of a
// 256-weight quant block, dequantized to fp16 in shared memory); fp16 tensor-core MMA with fp32 accumulation. The next
// step's weights and activations are loaded into registers while the tensor cores work on the current one.
template <int BT, int TY, bool DUAL, int KQ>
__global__ void __launch_bounds__(256) k_gemm(GemmArgs a) {
    using namespace nvcuda;
    constexpr int LD = 64 * KQ + 8;
    __shared__ __align__(32) __half Ws[(DUAL ? 2 : 1) * 64 * LD];
    __shared__ __align__(32) __half Xs[BT * LD];
    constexpr int FT = BT / 32, XC = 8 * KQ, XPT = (BT * XC + 255) / 256;
    int e = a.emap ? a.emap[blockIdx.z] : blockIdx.z, tb = blockIdx.y * BT;
    if (a.tlist) { int ti = a.tlist[blockIdx.z]; if (ti < 0) return; e = ti & 0xFFFF; tb = (ti >> 16) * BT; }
    int base = a.goff ? a.goff[e] : 0, cnt = a.gcnt ? a.gcnt[e] : a.T;
    const int sl = a.nsl > 1 ? blockIdx.y : 0;
    int t0 = a.nsl > 1 ? 0 : tb, n0 = blockIdx.x * 64;
    if (t0 >= cnt) return;
    const int bs = TY == T_Q4K ? 144 : TY == T_Q6K ? 210 : TY == T_Q8R ? 272 : 1024;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wn = warp & 3, wt = warp >> 2;
    const int r = tid >> 2, p = tid & 3, n = n0 + r;
    const bool wvalid = n < a.N;
    const uint8_t* wrow = a.W + (size_t)e * a.wexp + (size_t)(wvalid ? n : 0) * a.NB * bs;
    const uint8_t* wrow2 = DUAL ? a.W2 + (size_t)e * a.wexp + (size_t)(wvalid ? n : 0) * a.NB * bs : nullptr;
    const __half* xsrc[XPT];
#pragma unroll
    for (int j = 0; j < XPT; ++j) {
        int i = tid + j * 256, rr = i / XC, c = i % XC;
        xsrc[j] = nullptr;
        if (i < BT * XC && t0 + rr < cnt) {
            int row = base + t0 + rr;
            if (a.gidx) row = a.gidx[row] / a.gdiv;
            xsrc[j] = a.X + (size_t)row * a.ldx + c * 8;
        }
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FT], acc2[DUAL ? FT : 1];
#pragma unroll
    for (int f = 0; f < FT; ++f) wmma::fill_fragment(acc[f], 0.f);
    if (DUAL) {
#pragma unroll
        for (int f = 0; f < FT; ++f) wmma::fill_fragment(acc2[DUAL ? f : 0], 0.f);
    }
    WRaw<TY> wr[KQ], wr2[DUAL ? KQ : 1];
    uint4 xr[XPT];
    const int nall = a.NB * 4 / KQ, ks0 = a.nsl > 1 ? sl * (nall / a.nsl) : 0, nsteps = a.nsl > 1 ? ks0 + nall / a.nsl : nall;
    auto fetch = [&](int ks) {
        if (wvalid) {
#pragma unroll
            for (int q = 0; q < KQ; ++q) { wr[q].load(wrow, ks * KQ + q, p, a.NB); if (DUAL) wr2[DUAL ? q : 0].load(wrow2, ks * KQ + q, p, a.NB); }
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) xr[j] = xsrc[j] ? *(const uint4*)(xsrc[j] + ks * 64 * KQ) : make_uint4(0, 0, 0, 0);
    };
    fetch(ks0);
    for (int ks = ks0; ks < nsteps; ++ks) {
#pragma unroll
        for (int q = 0; q < KQ; ++q) {
            __align__(16) __half lo[8], hi[8];
            if (wvalid) wr[q].conv(ks * KQ + q, lo, hi);
            else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { lo[i] = __float2half(0.f); hi[i] = lo[i]; }
            }
            *(uint4*)(Ws + r * LD + q * 64 + p * 8) = *(const uint4*)lo;
            *(uint4*)(Ws + r * LD + q * 64 + 32 + p * 8) = *(const uint4*)hi;
            if (DUAL) {
                if (wvalid) wr2[DUAL ? q : 0].conv(ks * KQ + q, lo, hi);
                *(uint4*)(Ws + 64 * LD + r * LD + q * 64 + p * 8) = *(const uint4*)lo;
                *(uint4*)(Ws + 64 * LD + r * LD + q * 64 + 32 + p * 8) = *(const uint4*)hi;
            }
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            int i = tid + j * 256;
            if (i < BT * XC) *(uint4*)(Xs + (i / XC) * LD + (i % XC) * 8) = xr[j];
        }
        __syncthreads();
        if (ks + 1 < nsteps) fetch(ks + 1);
#pragma unroll
        for (int kk = 0; kk < 4 * KQ; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, Ws + wn * 16 * LD + kk * 16, LD);
#pragma unroll
            for (int f = 0; f < FT; ++f) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Xs + (wt * (BT / 2) + f * 16) * LD + kk * 16, LD);
                wmma::mma_sync(acc[f], fa, fb, acc[f]);
                if (DUAL) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa2;
                    wmma::load_matrix_sync(fa2, Ws + 64 * LD + wn * 16 * LD + kk * 16, LD);
                    wmma::mma_sync(acc2[DUAL ? f : 0], fa2, fb, acc2[DUAL ? f : 0]);
                }
            }
        }
        __syncthreads();
    }
    float* st = (float*)Ws + warp * 256;       // each warp stages one 16x16 tile at a time
    for (int pass = 0; pass < (DUAL ? 2 : 1); ++pass) {
        float* Yp = a.nsl > 1 ? a.YP + (size_t)sl * a.pstride : pass ? a.Y2 : a.Y;
#pragma unroll
        for (int f = 0; f < FT; ++f) {
            wmma::store_matrix_sync(st, pass ? acc2[DUAL ? f : 0] : acc[f], 16, wmma::mem_col_major);   // st[t * 16 + n]
            __syncwarp();
            for (int i = lane; i < 256; i += 32) {
                int tt = t0 + wt * (BT / 2) + f * 16 + (i >> 4), nn = n0 + wn * 16 + (i & 15);
                if (tt < cnt && nn < a.N) {
                    size_t o = (size_t)(base + tt) * a.ldy + nn;
                    Yp[o] = st[i] + (a.add && a.nsl <= 1 ? a.add[o] : 0.f);
                }
            }
            __syncwarp();
        }
    }
}

// Split-K: Y[r][n] = sum over slices of the partials (fixed order) + add.
__global__ void k_gemm_comb(const float* YP, int S, size_t pstride, float* Y, int ldy, int N, const float* add) {
    int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    size_t o = (size_t)blockIdx.y * ldy + n;
    float acc = add ? add[o] : 0.f;
    for (int s = 0; s < S; ++s) acc += YP[s * pstride + o];
    Y[o] = acc;
}
// Small projections (beta, alpha: 32 rows each) per token: one block per token, one warp per row.
__global__ void __launch_bounds__(256) k_pf_small(const __half* XH, const uint8_t* W1, int t1, const uint8_t* W2, int t2,
                                                  float* Y1, float* Y2) {
    __shared__ __align__(16) float xs[2048];
    __shared__ float sx[64];
    int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    for (int i = tid; i < 2048; i += 256) xs[i] = __half2float(XH[(size_t)t * 2048 + i]);
    __syncthreads();
    if (tid < 64) { float s = 0.f; for (int k = 0; k < 32; ++k) s += xs[tid * 32 + k]; sx[tid] = s; }
    __syncthreads();
    {
        int r = blockIdx.y * 8 + w;      // grid (tokens, 8): 8 of the 64 rows per block
        float v = r < 32 ? row_dot<8>(W1, t1, r, xs, sx, lane) : row_dot<8>(W2, t2, r - 32, xs, sx, lane);
        if (lane == 0) { if (r < 32) Y1[t * 32 + r] = v; else Y2[t * 32 + r - 32] = v; }
    }
}

// ---------------------------------------------------------------- per-row glue
__device__ __forceinline__ float embed_val(const uint8_t* E, int ty, int t, int i, int ne) {
    int nb = ne >> 8, j = i & 255;
    if (ty == T_Q4K) {
        const uint8_t* blk = E + ((size_t)t * nb + (i >> 8)) * 144;
        int c = j >> 6, l = j & 63;
        uint8_t q = blk[16 + c * 32 + (l & 31)];
        int v = l < 32 ? (q & 15) : (q >> 4), sc, m;
        q4k_sm(blk + 4, 2 * c + (l >= 32), sc, m);
        return h2f(blk) * (float)(sc * v) - h2f(blk + 2) * (float)m;
    } else if (ty == T_Q6K) {
        const uint8_t* blk = E + ((size_t)t * nb + (i >> 8)) * 210;
        int hf = j >> 7, l = j & 127, qd = l >> 5, ll = l & 31;
        const uint8_t* ql = blk + hf * 64;
        const uint8_t* qh = blk + 128 + hf * 32;
        const int8_t* sc = (const int8_t*)(blk + 192 + hf * 8);
        int a = (qd & 1) ? ql[ll + 32] : ql[ll];
        int nib = qd >= 2 ? (a >> 4) : (a & 15);
        int q = (nib | (((qh[ll] >> (2 * qd)) & 3) << 4)) - 32;
        return h2f(blk + 208) * (float)(sc[(ll >> 4) + 2 * qd] * q);
    }
    if (ty == T_Q8R) {
        const uint8_t* row = E + (size_t)t * (ne / 32 * 34);
        return h2f(row + ne + (i >> 5) * 2) * (float)(int8_t)row[i];
    }
    return ((const float*)E)[(size_t)t * ne + i];
}
__global__ void k_pf_embed(const uint8_t* E, int ty, const int* toks, int p0, float* X, const int* pp) {
    if (pp) p0 = *pp;      // graph replay: the start position lives on the device
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    X[(size_t)t * 2048 + i] = embed_val(E, ty, toks[p0 + t], i, 2048);
}
// RMS norm of each row -> fp16 for the GEMMs; optional per-row shared-expert gate sigmoid(gsh . xn).
__global__ void __launch_bounds__(256) k_pf_norm(const float* X, const float* nw, const float* gsh, __half* XH, float* SG, float eps) {
    __shared__ float red[8], red2[8];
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
    float sc = rsqrtf(tot / 2048.f + eps), g = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float y = v[i] * sc * nw[tid * 8 + i];
        XH[(size_t)t * 2048 + tid * 8 + i] = __float2half(y);
        if (gsh) g += gsh[tid * 8 + i] * y;
    }
    if (gsh) {
        g = warp_sum(g);
        if (lane == 0) red2[w] = g;
        __syncthreads();
        if (tid == 0) { float s = 0.f; for (int i = 0; i < 8; ++i) s += red2[i]; SG[t] = sigm(s); }
    }
}

// ---------------------------------------------------------------- gated delta net over a chunk
__global__ void k_pf_conv(const float* QKV, int T, const float* cw, const float* cs, float* CQ) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float in[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int tt = t - 3 + i;
        in[i] = tt >= 0 ? QKV[(size_t)tt * 8192 + c] : cs[c * 3 + 3 + tt];
    }
    const float* w = cw + c * 4;
    float o = in[0] * w[0] + in[1] * w[1] + in[2] * w[2] + in[3] * w[3];
    CQ[(size_t)t * 8192 + c] = o * sigm(o);
}
__global__ void k_pf_conv_state(const float* QKV, int T, const float* cs, float* cso) {
    int c = blockIdx.x * 256 + threadIdx.x;
    float s[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) { int tt = T - 3 + i; s[i] = tt >= 0 ? QKV[(size_t)tt * 8192 + c] : cs[c * 3 + 3 + tt]; }
    cso[c * 3] = s[0]; cso[c * 3 + 1] = s[1]; cso[c * 3 + 2] = s[2];
}
// per token: L2-normalized q and k heads (16 each), and per value head exp(g) and beta
__global__ void __launch_bounds__(256) k_pf_gdn_prep(const float* CQ, const float* Bb, const float* Ab, const float* dtb,
                                                     const float* A, float eps, float* QN, float* KN, float* GB) {
    int t = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int vec = w; vec < 32; vec += 8) {
        const float* src = CQ + (size_t)t * 8192 + vec * 128;   // vec 0..15 = q heads, 16..31 = k heads
        float v0 = src[lane], v1 = src[lane + 32], v2 = src[lane + 64], v3 = src[lane + 96];
        float inv = rsqrtf(warp_allsum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) + eps);
        float* dst = (vec < 16 ? QN + (size_t)t * 2048 + vec * 128 : KN + (size_t)t * 2048 + (vec - 16) * 128);
        dst[lane] = v0 * inv; dst[lane + 32] = v1 * inv; dst[lane + 64] = v2 * inv; dst[lane + 96] = v3 * inv;
    }
    if (threadIdx.x < 32) {
        int h = threadIdx.x;
        float al = Ab[t * 32 + h] + dtb[h];
        float sp = al > 20.f ? al : log1pf(expf(al));
        GB[t * 64 + h * 2] = expf(sp * A[h]);
        GB[t * 64 + h * 2 + 1] = sigm(Bb[t * 32 + h]);
    }
}
// 128 blocks: value head h = block/4, 32 rows (value index) per block. Each row is held by 8 lanes (16 state values
// each), so a warp carries 4 rows and every reduction is a 3-level shuffle tree. Per token the three dot products
// s.k, s.q, k.q are reduced together, using o = eg (s.q) + d (k.q) with d = (v - eg (s.k)) beta, so the serial chain
// is one reduction; the next token's inputs are fetched during the current step. Used for short runs (bursts, replay).
__global__ void __launch_bounds__(256) k_pf_gdn_scan(const float* S, const float* QN, const float* KN, const float* CQ,
                                                     const float* GB, float* O, int T, float* Sout) {
    int h = blockIdx.x >> 2, hk = h & 15, lane = threadIdx.x & 31, sub = lane & 7;
    int j = (blockIdx.x & 3) * 32 + (threadIdx.x >> 5) * 4 + (lane >> 3);
    const float* row = S + ((size_t)h * 128 + j) * 128 + sub * 16;
    float* rowo = Sout + ((size_t)h * 128 + j) * 128 + sub * 16;
    float st[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) { float4 v = ((const float4*)row)[i]; st[4*i] = v.x; st[4*i+1] = v.y; st[4*i+2] = v.z; st[4*i+3] = v.w; }
    const float scale = 0.08838834764831845f;
    float4 k4[4], q4[4];
    float v, eg, beta;
    auto load = [&](int t) {
        const float4* kp = (const float4*)(KN + (size_t)t * 2048 + hk * 128 + sub * 16);
        const float4* qp = (const float4*)(QN + (size_t)t * 2048 + hk * 128 + sub * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) { k4[i] = kp[i]; q4[i] = qp[i]; }
        eg = GB[t * 64 + h * 2]; beta = GB[t * 64 + h * 2 + 1];
        v = CQ[(size_t)t * 8192 + 4096 + h * 128 + j];
    };
    load(0);
    for (int t = 0; t < T; ++t) {
        float kc[16], qc[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kc[4*i] = k4[i].x; kc[4*i+1] = k4[i].y; kc[4*i+2] = k4[i].z; kc[4*i+3] = k4[i].w;
            qc[4*i] = q4[i].x; qc[4*i+1] = q4[i].y; qc[4*i+2] = q4[i].z; qc[4*i+3] = q4[i].w;
        }
        float vc = v, egc = eg, bc = beta;
        if (t + 1 < T) load(t + 1);
        float sk = 0.f, sq = 0.f, kq = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) { sk += st[i] * kc[i]; sq += st[i] * qc[i]; kq += kc[i] * qc[i]; }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            kq += __shfl_xor_sync(0xffffffffu, kq, o);
        }
        float d = (vc - egc * sk) * bc;
#pragma unroll
        for (int i = 0; i < 16; ++i) st[i] = st[i] * egc + d * kc[i];
        if (sub == 0) O[(size_t)t * 4096 + h * 128 + j] = (egc * sq + d * kq) * scale;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) ((float4*)rowo)[i] = make_float4(st[4*i], st[4*i+1], st[4*i+2], st[4*i+3]);
}
// Long chunks. 128 blocks of 32 warps: value head h = block/4, one state row (value index) per warp, 4 state values per lane.
// A warp runs about one instruction every few clock cycles however idle the SM is, so the time of a token step is the
// instruction count of one warp: with a row spread over a whole warp a step is about 45 instructions (it was about 120
// with 16 values per lane). The inputs of SCH tokens are staged in shared memory, and k.q, which is the same for every
// row, is computed once per token. o = eg (s.q) + d (k.q) with d = (v - eg (s.k)) beta.
__global__ void __launch_bounds__(1024) k_pf_gdn_scan_w(const float* S, const float* QN, const float* KN, const float* CQ,
                                                        const float* GB, float* O, int T, float* Sout) {
    constexpr int SCH = 32;
    __shared__ __align__(16) float sK[SCH * 128], sQ[SCH * 128], sV[SCH * 32], sG[SCH * 2], sKQ[SCH];
    const int h = blockIdx.x >> 2, hk = h & 15, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int jb = (blockIdx.x & 3) * 32, j = jb + w;
    const float4 s0 = *(const float4*)(S + ((size_t)h * 128 + j) * 128 + lane * 4);
    float a0 = s0.x, a1 = s0.y, a2 = s0.z, a3 = s0.w;
    const float scale = 0.08838834764831845f;
    for (int tc = 0; tc < T; tc += SCH) {
        const int nt = min(SCH, T - tc);
        for (int i = tid; i < nt * 128; i += 1024) {
            size_t o = (size_t)(tc + (i >> 7)) * 2048 + hk * 128 + (i & 127);
            sK[i] = KN[o]; sQ[i] = QN[o];
        }
        for (int i = tid; i < nt * 32; i += 1024) sV[i] = CQ[(size_t)(tc + (i >> 5)) * 8192 + 4096 + h * 128 + jb + (i & 31)];
        if (tid < nt * 2) sG[tid] = GB[(tc + (tid >> 1)) * 64 + h * 2 + (tid & 1)];
        __syncthreads();
        if (w < nt) {                                   // k.q of token tc + w
            const float4 kv = *(const float4*)(sK + w * 128 + lane * 4), qv = *(const float4*)(sQ + w * 128 + lane * 4);
            float s = (kv.x * qv.x + kv.y * qv.y) + (kv.z * qv.z + kv.w * qv.w);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) sKQ[w] = s;
        }
        __syncthreads();
        for (int tl = 0; tl < nt; ++tl) {
            const float4 kv = *(const float4*)(sK + tl * 128 + lane * 4), qv = *(const float4*)(sQ + tl * 128 + lane * 4);
            const float egc = sG[tl * 2], bc = sG[tl * 2 + 1], vc = sV[tl * 32 + w];
            float sk = (a0 * kv.x + a1 * kv.y) + (a2 * kv.z + a3 * kv.w);
            float sq = (a0 * qv.x + a1 * qv.y) + (a2 * qv.z + a3 * qv.w);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
            }
            const float d = (vc - egc * sk) * bc;
            a0 = a0 * egc + d * kv.x; a1 = a1 * egc + d * kv.y; a2 = a2 * egc + d * kv.z; a3 = a3 * egc + d * kv.w;
            if (lane == 0) O[(size_t)(tc + tl) * 4096 + h * 128 + j] = (egc * sq + d * sKQ[tl]) * scale;
        }
        __syncthreads();
    }
    *(float4*)(Sout + ((size_t)h * 128 + j) * 128 + lane * 4) = make_float4(a0, a1, a2, a3);
}
// per (token, value head): RMS norm (ssm_norm) times SiLU(z) -> fp16 input of ssm_out
__global__ void __launch_bounds__(128) k_pf_gdn_out(const float* O, const float* Z, const float* nw, float eps, __half* H) {
    __shared__ float red[4];
    int t = blockIdx.x >> 5, h = blockIdx.x & 31, j = threadIdx.x, lane = j & 31;
    size_t o = (size_t)t * 4096 + h * 128 + j;
    float v = O[o];
    float s = warp_sum(v * v);
    if (lane == 0) red[j >> 5] = s;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    float z = Z[o];
    H[o] = __float2half(v * inv * nw[j] * (z * sigm(z)));
}

// ---------------------------------------------------------------- full attention over a chunk
// per (token, head): q/k RMS norm + rotation; q to QR, k and v into the cache at position p0 + t
__global__ void __launch_bounds__(256) k_pf_attn_prep(const float* Qf, const float* Kb, const float* Vb, const float* qnw,
                                                      const float* knw, __half* Kc, __half* Vc, float* QR, int p0,
                                                      float theta_scale, float eps, const int* pp) {
    __shared__ float xs[256], red[8];
    if (pp) p0 = *pp;
    int t = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    float x = b < 16 ? Qf[(size_t)t * 8192 + b * 512 + d] : Kb[(size_t)t * 512 + (b - 16) * 256 + d];
    float tot = block256_sum(x * x, red);
    x = x * rsqrtf(tot / 256.f + eps) * (b < 16 ? qnw[d] : knw[d]);
    xs[d] = x;
    __syncthreads();
    int p = p0 + t;
    if (d < 64) {
        int i = d & 31;
        float th = (float)p * powf(theta_scale, (float)i), sn, cs;
        sincosf(th, &sn, &cs);
        x = d < 32 ? xs[i] * cs - xs[i + 32] * sn : xs[i] * sn + xs[i + 32] * cs;
    }
    if (b < 16) QR[((size_t)t * 16 + b) * 256 + d] = x;
    else {
        size_t off = ((size_t)p * 2 + (b - 16)) * 256 + d;
        Kc[off] = __float2half(x);
        Vc[off] = __float2half(Vb[(size_t)t * 512 + (b - 16) * 256 + d]);
    }
}
// grid (ceil(T/4), 2 KV heads); warp w = query head kvh*8+w for 4 consecutive tokens. Keys in blocks of 32 through shared
// memory; lane j scores key j against the 4 queries; online softmax; each lane accumulates 8 output dims.
static const int ATT_SMEM = 8 * 4 * 256 * 4 + 32 * 258 * 2 + 32 * 256 * 2;
__global__ void __launch_bounds__(256) k_pf_attn(const float* QR, const __half* Kc, const __half* Vc, const float* Qf,
                                                 int p0, int T, __half* OUT, float scale, const int* pp) {
    if (pp) p0 = *pp;
    extern __shared__ __align__(16) unsigned char sm[];
    float* Qs = (float*)sm;                                // [8 heads][4 tokens][256]
    __half* Ks = (__half*)(sm + 8 * 4 * 256 * 4);          // [32][258]
    __half* Vs = Ks + 32 * 258;                            // [32][256]
    int kvh = blockIdx.y, tt0 = blockIdx.x * 4, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, hq = kvh * 8 + w;
    for (int i = tid; i < 8 * 4 * 256; i += 256) {
        int hh = i >> 10, r = (i >> 8) & 3, d = i & 255, t = tt0 + r;
        Qs[i] = t < T ? QR[((size_t)t * 16 + kvh * 8 + hh) * 256 + d] : 0.f;
    }
    int nt = min(4, T - tt0);
    int pmax = p0 + tt0 + nt - 1;
    float m[4], l[4], o[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) { m[r] = -INFINITY; l[r] = 0.f; for (int d = 0; d < 8; ++d) o[r][d] = 0.f; }
    const float* q = Qs + w * 4 * 256;
    for (int kb = 0; kb * 32 <= pmax; ++kb) {
        __syncthreads();
        for (int i = tid; i < 32 * 128; i += 256) {      // K as half2 pairs, padded rows
            int j = i >> 7, d2 = i & 127, key = kb * 32 + j;
            __half2 v = key <= pmax ? ((const __half2*)(Kc + ((size_t)key * 2 + kvh) * 256))[d2] : __floats2half2_rn(0.f, 0.f);
            ((__half2*)(Ks + j * 258))[d2] = v;
        }
        for (int i = tid; i < 32 * 32; i += 256) {       // V as uint4 (8 halves)
            int j = i >> 5, c = i & 31, key = kb * 32 + j;
            uint4 v = key <= pmax ? *(const uint4*)(Vc + ((size_t)key * 2 + kvh) * 256 + c * 8) : make_uint4(0, 0, 0, 0);
            *(uint4*)(Vs + j * 256 + c * 8) = v;
        }
        __syncthreads();
        int key = kb * 32 + lane;
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        const __half2* kr = (const __half2*)(Ks + lane * 258);
        for (int d2 = 0; d2 < 128; ++d2) {
            float2 kf = __half22float2(kr[d2]);
#pragma unroll
            for (int r = 0; r < 4; ++r) s[r] += kf.x * q[r * 256 + 2 * d2] + kf.y * q[r * 256 + 2 * d2 + 1];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int pr = p0 + tt0 + r;
            float sv = key <= pr ? s[r] * scale : -INFINITY;
            float mb = sv;
            for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            float nm = fmaxf(m[r], mb);
            float corr = (m[r] == -INFINITY) ? 0.f : expf(m[r] - nm);
            float p = sv == -INFINITY ? 0.f : expf(sv - nm);
            l[r] = l[r] * corr + warp_allsum(p);
#pragma unroll
            for (int d = 0; d < 8; ++d) o[r][d] *= corr;
            for (int jj = 0; jj < 32; ++jj) {
                float pj = __shfl_sync(0xffffffffu, p, jj);
                if (pj != 0.f) {
                    uint4 raw = *(const uint4*)(Vs + jj * 256 + lane * 8);
                    const __half2* hv = (const __half2*)&raw;
#pragma unroll
                    for (int d = 0; d < 4; ++d) { float2 f = __half22float2(hv[d]); o[r][2 * d] += pj * f.x; o[r][2 * d + 1] += pj * f.y; }
                }
            }
            m[r] = nm;
        }
    }
    for (int r = 0; r < nt; ++r) {
        int t = tt0 + r;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            int dd = lane * 8 + d;
            float g = Qf[(size_t)t * 8192 + hq * 512 + 256 + dd];
            OUT[(size_t)t * 4096 + hq * 256 + dd] = __float2half(o[r][d] / l[r] * sigm(g));
        }
    }
}


// Causal attention with tensor cores. Block = (8 consecutive tokens x the 8 query heads of one KV head) = 64 query rows
// sharing each 32-key K/V tile. Pass 1: S = Q K^T per tile -> running row max and sum. Pass 2: recompute S,
// P = exp(S - max) / sum in fp16, O += P V. Two passes avoid rescaling the MMA accumulators.
static const int FA_LD = 264, FA_SMEM = 64 * FA_LD * 2 + 2 * 32 * FA_LD * 2 + 64 * 36 * 4 + 64 * 40 * 2 + 64 * 2 * 4;
__global__ void __launch_bounds__(256) k_pf_fa(const float* QR, const __half* Kc, const __half* Vc, const float* Qf,
                                               int p0, int T, __half* OUT, float scale, const int* pp) {
    if (pp) p0 = *pp;
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char sm[];
    __half* Qs = (__half*)sm;                       // [64][264]  row = tl*8 + head
    __half* Ks = Qs + 64 * FA_LD;                   // [32][264]
    __half* Vs = Ks + 32 * FA_LD;                   // [32][264]
    float* Ss = (float*)(Vs + 32 * FA_LD);          // [64][36]
    __half* Ps = (__half*)(Ss + 64 * 36);           // [64][40]
    float* rm = (float*)(Ps + 64 * 40);             // [64] row max
    float* rl = rm + 64;                            // [64] row sum
    int kvh = blockIdx.y, t0 = blockIdx.x * 8, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 64 * 256; i += 256) {
        int r = i >> 8, d = i & 255, tl = r >> 3, hh = r & 7, t = t0 + tl;
        float v = t < T ? QR[((size_t)t * 16 + kvh * 8 + hh) * 256 + d] * scale : 0.f;
        Qs[r * FA_LD + d] = __float2half(v);
    }
    if (tid < 64) { rm[tid] = -INFINITY; rl[tid] = 0.f; }
    int nt = min(8, T - t0), pmax = p0 + t0 + nt - 1, nkb = pmax / 32 + 1;
    const int r4 = tid >> 2, part = tid & 3, qpos = p0 + t0 + (r4 >> 3);
    auto load_tile = [&](int kb, bool withv) {
        for (int i = tid; i < 32 * 32; i += 256) {
            int j = i >> 5, c = i & 31, key = kb * 32 + j;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (key <= pmax) {
                size_t off = ((size_t)key * 2 + kvh) * 256 + c * 8;
                kv = *(const uint4*)(Kc + off);
                if (withv) vv = *(const uint4*)(Vc + off);
            }
            *(uint4*)(Ks + j * FA_LD + c * 8) = kv;
            if (withv) *(uint4*)(Vs + j * FA_LD + c * 8) = vv;
        }
    };
    auto scores = [&]() {   // Ss = Qs Ks^T, one 16x16 tile per warp
        int rb = warp & 3, cb = warp >> 2;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, Qs + rb * 16 * FA_LD + kk * 16, FA_LD);
            wmma::load_matrix_sync(fb, Ks + cb * 16 * FA_LD + kk * 16, FA_LD);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(Ss + rb * 16 * 36 + cb * 16, acc, 36, wmma::mem_row_major);
    };
    // pass 1: row max and sum
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
        load_tile(kb, false);
        __syncthreads();
        scores();
        __syncthreads();
        float x[8], mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int key = kb * 32 + part * 8 + c;
            x[c] = key <= qpos ? Ss[r4 * 36 + part * 8 + c] : -INFINITY;
            mx = fmaxf(mx, x[c]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float m0 = rm[r4], nm = fmaxf(m0, mx), sum = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) sum += x[c] == -INFINITY ? 0.f : expf(x[c] - nm);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        __syncwarp();
        if (part == 0) { rl[r4] = (m0 == -INFINITY ? 0.f : rl[r4] * expf(m0 - nm)) + sum; rm[r4] = nm; }
    }
    // pass 2: O = softmax(S) V; warp owns rows (warp&3)*16.. and dims (warp>>2)*128 .. +128 (8 fragments)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(oacc[f], 0.f);
    for (int kb = 0; kb < nkb; ++kb) {
        __syncthreads();
        load_tile(kb, true);
        __syncthreads();
        scores();
        __syncthreads();
        float M = rm[r4], inv = 1.f / rl[r4];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int key = kb * 32 + part * 8 + c;
            float pv = key <= qpos ? expf(Ss[r4 * 36 + part * 8 + c] - M) * inv : 0.f;
            Ps[r4 * 40 + part * 8 + c] = __float2half(pv);
        }
        __syncthreads();
        int rb = warp & 3, db = (warp >> 2) * 8;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, Ps + rb * 16 * 40 + kk * 16, 40);
#pragma unroll
            for (int f = 0; f < 8; ++f) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, Vs + kk * 16 * FA_LD + (db + f) * 16, FA_LD);
                wmma::mma_sync(oacc[f], fa, fb, oacc[f]);
            }
        }
    }
    __syncthreads();
    float* st = (float*)Ks + warp * 256;            // per-warp 16x16 staging
    int rb = warp & 3, db = (warp >> 2) * 8;
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        wmma::store_matrix_sync(st, oacc[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            int r = rb * 16 + (i >> 4), d = (db + f) * 16 + (i & 15), tl = r >> 3, hq = kvh * 8 + (r & 7), t = t0 + tl;
            if (tl < nt) {
                float g = Qf[(size_t)t * 8192 + hq * 512 + 256 + d];
                OUT[(size_t)t * 4096 + hq * 256 + d] = __float2half(st[i] * sigm(g));
            }
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------- MoE routing and combine
__global__ void __launch_bounds__(256) k_pf_route(const float* RL, int* SEL, float* WT, int* cnt) {
    __shared__ float l[256], sv[8];
    int t = blockIdx.x, i = threadIdx.x;
    l[i] = RL[(size_t)t * 256 + i];
    __syncthreads();
    float me = l[i];
    int rank = 0;
    for (int j = 0; j < 256; ++j) { float o = l[j]; rank += (o > me) || (o == me && j < i); }
    if (rank < 8) { SEL[t * 8 + rank] = i; sv[rank] = me; atomicAdd(&cnt[i], 1); }
    __syncthreads();
    if (i == 0) {
        float e[8], s = 0.f;
        for (int r = 0; r < 8; ++r) { e[r] = expf(sv[r] - sv[0]); s += e[r]; }
        for (int r = 0; r < 8; ++r) WT[t * 8 + r] = e[r] / s;
    }
}
__global__ void k_pf_scan(const int* cnt, int* off, int* cur, int* act, int* tiles, int bsh) {   // token tile = 1 << bsh
    __shared__ int c[256];
    int i = threadIdx.x;
    c[i] = cnt[i];
    cur[i] = 0;
    __syncthreads();
    // every thread ranks its own expert (no serial pass): offset = tokens of the experts before it; slot in the
    // active-first order = active experts before it, or after all active ones if it has no tokens
    int before = 0, act_before = 0, nact = 0, tiles_before = 0;
    for (int k = 0; k < 256; ++k) {
        int v = c[k];
        if (k < i) { before += v; act_before += v > 0; tiles_before += (v + (1 << bsh) - 1) >> bsh; }
        nact += v > 0;
    }
    if (tiles) for (int m = 0; (m << bsh) < c[i]; ++m) tiles[tiles_before + m] = i | (m << 16);   // the rest of the list stays -1
    off[i] = before;
    act[c[i] > 0 ? act_before : nact + (i - act_before)] = i;
}
__global__ void k_pf_fill(const int* SEL, int n, const int* off, int* cur, int* LIST, int* INV) {
    int a = blockIdx.x * 256 + threadIdx.x;
    if (a >= n) return;
    int e = SEL[a], i = off[e] + atomicAdd(&cur[e], 1);
    LIST[i] = a;
    INV[a] = i;
}
// h = weight * SiLU(gate) * up -> fp16. Routed rows take the weight of their assignment, shared rows the per-token gate.
__global__ void k_pf_swiglu(const float* GU, const int* LIST, const float* WT, const float* SG, int rows, __half* H) {
    int i = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (i >= rows) return;
    float g = GU[(size_t)i * 1024 + c], u = GU[(size_t)i * 1024 + 512 + c];
    float w = LIST ? WT[LIST[i]] : SG[i];
    H[(size_t)i * 512 + c] = __float2half(w * (g * sigm(g)) * u);
}
__global__ void k_pf_combine(const float* X, const float* D, const int* INV, const float* SD, float* Y) {
    int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    size_t o = (size_t)t * 2048 + i;
    float acc = X[o] + SD[o];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc += D[(size_t)INV[t * 8 + k] * 2048 + i];
    Y[o] = acc;
}

// ---------------------------------------------------------------- host side
struct PF {
    bool ready = false;
    float *X, *Y, *QKV, *Z, *Bb, *Ab, *CQ, *QN, *KN, *GB, *O, *KB, *VB, *QR, *SG, *RL, *WT, *GU, *D, *SGU, *SD;
    __half *XH, *H16, *HE, *SH16;
    int *SEL, *cnt, *off, *cur, *LIST, *INV, *act, *tiles;
    float* YP = nullptr;
    // burst mode: per recurrent layer, the scan inputs of every token are kept and the new state goes to a side
    // buffer, so the live state is untouched until the caller commits some prefix of the tokens
    bool bm = false; int bmax = 0;
    float* bHn = nullptr;            // burst mode: final hidden state of every position (for the MTP block)
    float *bQKV = nullptr, *bCQ = nullptr, *bQN = nullptr, *bKN = nullptr, *bGB = nullptr, *bS = nullptr, *bcs = nullptr;
};
static bool pf_alloc(PF& p) {
    if (p.ready) return true;
    const size_t T = PF_MAX, A = PF_MAX * 8;
    auto f = [&](float** q, size_t n) -> bool { CKB(cudaMalloc(q, n * 4)); return true; };
    auto h = [&](__half** q, size_t n) -> bool { CKB(cudaMalloc(q, n * 2)); return true; };
    auto i = [&](int** q, size_t n) -> bool { CKB(cudaMalloc(q, n * 4)); return true; };
    bool ok = f(&p.X, T * 2048) && f(&p.Y, T * 2048) && f(&p.QKV, T * 8192) && f(&p.Z, T * 4096) && f(&p.Bb, T * 32) &&
              f(&p.Ab, T * 32) && f(&p.CQ, T * 8192) && f(&p.QN, T * 2048) && f(&p.KN, T * 2048) && f(&p.GB, T * 64) &&
              f(&p.O, T * 4096) && f(&p.KB, T * 512) && f(&p.VB, T * 512) && f(&p.QR, T * 4096) && f(&p.SG, T) &&
              f(&p.RL, T * 256) && f(&p.WT, A) && f(&p.GU, A * 1024) && f(&p.D, A * 2048) && f(&p.SGU, T * 1024) &&
              f(&p.SD, T * 2048) && h(&p.XH, T * 2048) && h(&p.H16, T * 4096) && h(&p.HE, A * 512) && h(&p.SH16, T * 512) &&
              i(&p.SEL, A) && i(&p.cnt, 256) && i(&p.off, 256) && i(&p.cur, 256) && i(&p.LIST, A) && i(&p.INV, A) && i(&p.act, 256) && i(&p.tiles, 256 + A / 32 + 16) && f(&p.YP, YP_FLOATS);
    if (!ok) return false;
    CKB(cudaFuncSetAttribute(k_pf_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_SMEM));
    CKB(cudaFuncSetAttribute(k_pf_fa, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM));
    p.ready = true;
    return true;
}
static void gemm(cudaStream_t s, const uint8_t* W, int ty, int NB, int N, const __half* X, int T, float* Y, int ldy,
                 const float* add = nullptr, int experts = 1, size_t wexp = 0, const int* goff = nullptr,
                 const int* gcnt = nullptr, const int* gidx = nullptr, int gdiv = 1, int max_rows = 0,
                 const uint8_t* W2 = nullptr, float* Y2 = nullptr) {
    GemmArgs a{};
    a.W = W; a.ty = ty; a.NB = NB; a.N = N; a.wexp = wexp;
    a.X = X; a.ldx = NB * 256; a.gidx = gidx; a.gdiv = gdiv;
    a.T = T; a.goff = goff; a.gcnt = gcnt; a.Y = Y; a.ldy = ldy; a.add = add; a.W2 = W2; a.Y2 = Y2;
    int rows = max_rows ? max_rows : T;
    int bt;
    if (experts > 1) bt = T * 8 / experts <= 24 ? 32 : 64;
    else {   // largest token tile that still gives at least 2 blocks per SM (128 SMs on a 4090)
        int nb = (N + 63) / 64;
        bt = nb * ((rows + 255) / 256) >= 256 ? 256 : nb * ((rows + 63) / 64) >= 256 ? 64 : 32;
        if (g_yp && !W2 && rows > 32 && rows <= 64 && N <= 8192) bt = 64;   // one token tile, so split-K applies
        if (g_bt_force && !W2) bt = g_bt_force;
    }
    dim3 grid((N + 63) / 64, (rows + bt - 1) / bt, experts);
    if (experts > 1 && g_emap) { a.emap = g_emap; grid.z = std::min(experts, g_zgrid); }
    // few tokens: one token tile, so use the y dimension for K slices of 256 (4 steps each) and sum the partials after
    const int R = experts > 1 ? T * 8 : T, nall = NB * 4;
    // (not for the 8,192-row projections: they already fill the GPU and measured no faster split)
    static const int sps = getenv("SPW_SPLIT_STEPS") ? std::max(1, atoi(getenv("SPW_SPLIT_STEPS"))) : 4;   // K steps per slice
    int S = (!W2 && g_yp && grid.y == 1 && T <= 64 && N < 8192 && nall % sps == 0) ? nall / sps : 1;
    while (S > 1 && ((size_t)S * R * ldy > YP_FLOATS || nall % S)) S /= 2;                                 // partials must fit
    if (S > 1) { a.nsl = S; a.YP = g_yp; a.pstride = (size_t)R * ldy; grid.y = S; }
    else if (experts > 1 && g_tiles) { a.tlist = g_tiles; grid.y = 1; grid.z = g_ntiles; }
#define GEMM_GO(BTV, D, KQV) \
    if (ty == T_Q4K) k_gemm<BTV, T_Q4K, D, KQV><<<grid, 256, 0, s>>>(a); \
    else if (ty == T_Q6K) k_gemm<BTV, T_Q6K, D, KQV><<<grid, 256, 0, s>>>(a); \
    else if (ty == T_Q8R) k_gemm<BTV, T_Q8R, D, KQV><<<grid, 256, 0, s>>>(a); \
    else k_gemm<BTV, T_F32, D, KQV><<<grid, 256, 0, s>>>(a);
    if (W2) {                                 // dual GEMMs stay within 48 KB of static shared memory: tiles of 32 or 64
        if (bt == 256) { bt = 64; grid.y = (rows + 63) / 64; }
        if (bt == 32) { GEMM_GO(32, true, 1) } else { GEMM_GO(64, true, 1) }
    } else if (bt == 32) { GEMM_GO(32, false, 1) } else if (bt == 64) { GEMM_GO(64, false, 1) } else { GEMM_GO(256, false, 1) }
#undef GEMM_GO
    if (S > 1) k_gemm_comb<<<dim3((N + 255) / 256, R), 256, 0, s>>>(g_yp, S, a.pstride, Y, ldy, N, add);
}
static void pf_mtp(Engine& e, PF& p, int p0, int T, const int* pp);   // mtp.inc
// Run tokens toks[p0 .. p0+T) through every layer (no output head). Updates recurrent states and the KV cache.
static void pf_chunk(Engine& e, PF& p, int p0, int T) {
    cudaStream_t s = e.s;
    int ri = 0;
    g_yp = getenv("SPW_NOSPLITK") ? nullptr : p.YP;
    const int* pp = p.bm ? e.pos : nullptr;
    k_pf_embed<<<dim3(8, T), 256, 0, s>>>(e.embd, e.t_embd, e.toks, p0, p.X, pp);
    for (size_t il = 0; il < e.L.size(); ++il) {
        const Layer& l = e.L[il];
        k_pf_norm<<<T, 256, 0, s>>>(p.X, l.attn_norm, nullptr, p.XH, nullptr, e.eps);
        if (l.recr) {
            float *rQKV = p.QKV, *rCQ = p.CQ, *rQN = p.QN, *rKN = p.KN, *rGB = p.GB, *rS = l.S, *rcs = l.conv_s;
            if (p.bm) {
                size_t o = (size_t)ri * p.bmax;
                rQKV = p.bQKV + o * 8192; rCQ = p.bCQ + o * 8192; rQN = p.bQN + o * 2048; rKN = p.bKN + o * 2048; rGB = p.bGB + o * 64;
                rS = p.bS + (size_t)ri * 32 * 128 * 128; rcs = p.bcs + (size_t)ri * 8192 * 3;
            }
            ++ri;
            gemm(s, l.qkv, l.t_qkv, 8, 8192, p.XH, T, rQKV, 8192);
            gemm(s, l.gate, l.t_gate, 8, 4096, p.XH, T, p.Z, 4096);
            if (e.batch == 2) {   // debug: tensor-core path for the small projections too (batch 3: old attention)
                gemm(s, l.beta, l.t_beta, 8, 32, p.XH, T, p.Bb, 32);
                gemm(s, l.alpha, l.t_alpha, 8, 32, p.XH, T, p.Ab, 32);
            } else k_pf_small<<<dim3(T, 8), 256, 0, s>>>(p.XH, l.beta, l.t_beta, l.alpha, l.t_alpha, p.Bb, p.Ab);
            k_pf_conv<<<dim3(8192 / 256, T), 256, 0, s>>>(rQKV, T, l.conv_w, l.conv_s, rCQ);
            k_pf_conv_state<<<8192 / 256, 256, 0, s>>>(rQKV, T, l.conv_s, rcs);
            k_pf_gdn_prep<<<T, 256, 0, s>>>(rCQ, p.Bb, p.Ab, l.dt_bias, l.ssm_a, e.eps, rQN, rKN, rGB);
            static const bool wide_scan = !getenv("SPW_OLDSCAN");
            if (T > 64 && wide_scan) k_pf_gdn_scan_w<<<128, 1024, 0, s>>>(l.S, rQN, rKN, rCQ, rGB, p.O, T, rS);
            else k_pf_gdn_scan<<<128, 256, 0, s>>>(l.S, rQN, rKN, rCQ, rGB, p.O, T, rS);
            k_pf_gdn_out<<<T * 32, 128, 0, s>>>(p.O, p.Z, l.ssm_norm, e.eps, p.H16);
            gemm(s, l.ssm_out, l.t_ssm_out, 16, 2048, p.H16, T, p.Y, 2048, p.X);
        } else {
            gemm(s, l.q, l.t_q, 8, 8192, p.XH, T, p.QKV, 8192);
            gemm(s, l.k, l.t_k, 8, 512, p.XH, T, p.KB, 512);
            gemm(s, l.v, l.t_v, 8, 512, p.XH, T, p.VB, 512);
            k_pf_attn_prep<<<dim3(T, 18), 256, 0, s>>>(p.QKV, p.KB, p.VB, l.qn, l.kn, l.Kc, l.Vc, p.QR, p0, e.theta_scale, e.eps, pp);
            if (e.batch == 3) k_pf_attn<<<dim3((T + 3) / 4, 2), 256, ATT_SMEM, s>>>(p.QR, l.Kc, l.Vc, p.QKV, p0, T, p.H16, 0.0625f, pp);
            else k_pf_fa<<<dim3((T + 7) / 8, 2), 256, FA_SMEM, s>>>(p.QR, l.Kc, l.Vc, p.QKV, p0, T, p.H16, 0.0625f, pp);
            gemm(s, l.o, l.t_o, 16, 2048, p.H16, T, p.Y, 2048, p.X);
        }
        std::swap(p.X, p.Y);
        // MoE
        k_pf_norm<<<T, 256, 0, s>>>(p.X, l.post_norm, l.gsh, p.XH, p.SG, e.eps);
        gemm(s, (const uint8_t*)l.router, T_F32, 8, 256, p.XH, T, p.RL, 256);
        cudaMemsetAsync(p.cnt, 0, 256 * 4, s);
        k_pf_route<<<T, 256, 0, s>>>(p.RL, p.SEL, p.WT, p.cnt);
        const int ebt = T * 8 / 256 <= 24 ? 32 : 64;                // the token tile gemm() picks for the expert GEMMs
        const int ntl = T * 8 / ebt + std::min(256, T * 8);        // at most one partly filled tile per active expert
        static const bool use_tiles = !getenv("SPW_NOTILES");
        int* tiles = use_tiles && T > 64 ? p.tiles : nullptr;     // short runs use split-K over the active experts instead
        if (tiles) cudaMemsetAsync(tiles, 0xFF, (size_t)ntl * 4, s);
        k_pf_scan<<<1, 256, 0, s>>>(p.cnt, p.off, p.cur, p.act, tiles, ebt == 32 ? 5 : 6);
        g_emap = p.act; g_zgrid = std::min(256, T * 8);
        g_tiles = tiles; g_ntiles = ntl;
        k_pf_fill<<<(T * 8 + 255) / 256, 256, 0, s>>>(p.SEL, T * 8, p.off, p.cur, p.LIST, p.INV);
        const size_t gub = (size_t)512 * 8 * 144;            // bytes per expert of gate / up (512 rows x 8 Q4_K blocks)
        gemm(s, l.wg, T_Q4K, 8, 512, p.XH, T, p.GU, 1024, nullptr, 256, gub, p.off, p.cnt, p.LIST, 8, T);
        gemm(s, l.wu, T_Q4K, 8, 512, p.XH, T, p.GU + 512, 1024, nullptr, 256, gub, p.off, p.cnt, p.LIST, 8, T);
        k_pf_swiglu<<<dim3(2, T * 8), 256, 0, s>>>(p.GU, p.LIST, p.WT, nullptr, T * 8, p.HE);
        const size_t db = (size_t)2048 * 2 * (l.t_wd == T_Q6K ? 210 : 144);
        gemm(s, l.wd, l.t_wd, 2, 2048, p.HE, T, p.D, 2048, nullptr, 256, db, p.off, p.cnt, nullptr, 1, T);
        g_emap = nullptr; g_tiles = nullptr;
        gemm(s, l.wgs, l.t_gs, 8, 512, p.XH, T, p.SGU, 1024);
        gemm(s, l.wus, l.t_gs, 8, 512, p.XH, T, p.SGU + 512, 1024);
        k_pf_swiglu<<<dim3(2, T), 256, 0, s>>>(p.SGU, nullptr, nullptr, p.SG, T, p.SH16);
        gemm(s, l.wds, l.t_ds, 2, 2048, p.SH16, T, p.SD, 2048);
        k_pf_combine<<<dim3(8, T), 256, 0, s>>>(p.X, p.D, p.INV, p.SD, p.Y);
        std::swap(p.X, p.Y);
    }
    if (e.has_mtp && e.mtp_on) pf_mtp(e, p, p0, T, pp);
    g_yp = nullptr;
}
