
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
using std::min;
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

int main() {
    const int TM = 4096;
    std::vector<float> S(32 * 128 * 128), QN((size_t)TM * 2048), KN((size_t)TM * 2048), CQ((size_t)TM * 8192), GB((size_t)TM * 64);
    srand(1);
    auto rnd = []() { return (rand() / (float)RAND_MAX) * 2.f - 1.f; };
    for (auto& v : S) v = rnd() * 0.1f;
    for (auto& v : QN) v = rnd() * 0.0884f;
    for (auto& v : KN) v = rnd() * 0.0884f;
    for (auto& v : CQ) v = rnd();
    for (size_t i = 0; i < GB.size(); i += 2) { GB[i] = 0.9f + 0.1f * fabsf(rnd()); GB[i + 1] = fabsf(rnd()); }
    float *dS, *dQN, *dKN, *dCQ, *dGB, *dO1, *dO2, *dS1, *dS2;
    auto up = [](float** d, const std::vector<float>& h) { cudaMalloc(d, h.size() * 4); cudaMemcpy(*d, h.data(), h.size() * 4, cudaMemcpyHostToDevice); };
    up(&dS, S); up(&dQN, QN); up(&dKN, KN); up(&dCQ, CQ); up(&dGB, GB);
    cudaMalloc(&dO1, (size_t)TM * 4096 * 4); cudaMalloc(&dO2, (size_t)TM * 4096 * 4);
    cudaMalloc(&dS1, S.size() * 4); cudaMalloc(&dS2, S.size() * 4);
    std::vector<float> o1((size_t)TM * 4096), o2((size_t)TM * 4096), s1(S.size()), s2(S.size());
    int Ts[] = {1, 5, 32, 33, 100, 700, 952, 1024, 1990, 2000, 2048, 4096};
    for (int T : Ts) {
        k_pf_gdn_scan<<<128, 256>>>(dS, dQN, dKN, dCQ, dGB, dO1, T, dS1);
        k_pf_gdn_scan_w<<<128, 1024>>>(dS, dQN, dKN, dCQ, dGB, dO2, T, dS2);
        cudaError_t err = cudaDeviceSynchronize();
        cudaMemcpy(o1.data(), dO1, (size_t)T * 4096 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(o2.data(), dO2, (size_t)T * 4096 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), dS1, S.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(s2.data(), dS2, S.size() * 4, cudaMemcpyDeviceToHost);
        double mo = 0, ms = 0, ao = 0, as = 0; int to = -1;
        for (size_t i = 0; i < (size_t)T * 4096; ++i) { double d = fabs(o1[i] - o2[i]); if (d > mo) { mo = d; to = (int)(i / 4096); } ao = std::max(ao, (double)fabs(o1[i])); }
        for (size_t i = 0; i < S.size(); ++i) { ms = std::max(ms, (double)fabs(s1[i] - s2[i])); as = std::max(as, (double)fabs(s1[i])); }
        printf("T %5d: err %d  output max diff %.3e (at token %d, max |o| %.3e)  state max diff %.3e (max |s| %.3e)\n", T, (int)err, mo, to, ao, ms, as);
    }
    return 0;
}
