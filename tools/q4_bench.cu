// Expert kernel microbenchmark for the qwen4exp engine: random bytes in a slot cache, 10 random experts per call.
// Compares the raw GGUF decode (one warp per row), a depth 1 layout, and the N4 nibble format. build: tools\q4_bench.bat
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../engine/q4_kernels.inc"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
static const int TOPE = 10;

// V0: raw format, one warp per (expert, row)
template <int TY> __global__ void __launch_bounds__(256) k_v0(const uint8_t* slots, const int* sidx, size_t slot, size_t rb, int n_sub,
                                                              int rows, const float* x, int xstride, float* y) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= TOPE * rows) return;
    const int e = i / rows, r = i % rows;
    const float a = q4_row_dot<TY>(slots + (size_t)sidx[e] * slot + (size_t)r * rb, n_sub, x + (size_t)e * xstride, lane);
    if (lane == 0) y[i] = a;
}
// V1: raw format, every sub-block on its own lane (no loop), parts of a row summed with an atomic
template <int TY> __global__ void __launch_bounds__(256) k_v1(const uint8_t* slots, const int* sidx, size_t slot, size_t rb, int n_sub,
                                                              int rows, int parts, const float* x, int xstride, float* y) {
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int i = w / parts, s = (w % parts) * 32 + lane;
    if (i >= TOPE * rows) return;
    const int e = i / rows, r = i % rows;
    float a = s < n_sub ? q4_sub_dot<TY>(slots + (size_t)sidx[e] * slot + (size_t)r * rb, s, x + (size_t)e * xstride + s * 32) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) atomicAdd(y + i, a);
}
// N4: row = [n_sub x 16 bytes of nibble codes][n_sub x (fp16 d, byte of two 4 bit scale steps, pad)]
__device__ __forceinline__ float n4_t(uint32_t c, uint64_t tlo, uint64_t thi) {
    return (float)(int8_t)(((c & 8) ? thi : tlo) >> ((c & 7) * 8));
}
__device__ __forceinline__ float n4_word(uint32_t w, const float4* xv, uint64_t tlo, uint64_t thi) {
    const float4 f0 = xv[0], f1 = xv[1];
    return n4_t(w & 15, tlo, thi) * f0.x + n4_t((w >> 4) & 15, tlo, thi) * f0.y + n4_t((w >> 8) & 15, tlo, thi) * f0.z +
           n4_t((w >> 12) & 15, tlo, thi) * f0.w + n4_t((w >> 16) & 15, tlo, thi) * f1.x + n4_t((w >> 20) & 15, tlo, thi) * f1.y +
           n4_t((w >> 24) & 15, tlo, thi) * f1.z + n4_t(w >> 28, tlo, thi) * f1.w;
}
__device__ __forceinline__ float n4_sub(const uint8_t* row, int n_sub, int s, const float* x, uint64_t tlo, uint64_t thi, float A, float B) {
    const uint4 w = *(const uint4*)(row + s * 16);
    const uint32_t sc = *(const uint32_t*)(row + n_sub * 16 + s * 4);
    const float4* xv = (const float4*)x;
    const float d = __half2float(__ushort_as_half((unsigned short)sc));
    const float a0 = n4_word(w.x, xv, tlo, thi) + n4_word(w.y, xv + 2, tlo, thi);
    const float a1 = n4_word(w.z, xv + 4, tlo, thi) + n4_word(w.w, xv + 6, tlo, thi);
    return d * ((A + B * (float)((sc >> 16) & 15)) * a0 + (A + B * (float)((sc >> 20) & 15)) * a1);
}
__global__ void __launch_bounds__(256) k_n4(const uint8_t* slots, const int* sidx, size_t slot, size_t rb, int n_sub, int rows, int parts,
                                            const float* x, int xstride, float* y, uint64_t tlo, uint64_t thi, float A, float B) {
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int i = w / parts, p = w % parts;
    if (i >= TOPE * rows) return;
    const int e = i / rows, r = i % rows;
    const uint8_t* row = slots + (size_t)sidx[e] * slot + (size_t)r * rb;
    const float* xe = x + (size_t)e * xstride;
    float a = 0.f;
    for (int s = p * 32 + lane; s < n_sub; s += parts * 32) a += n4_sub(row, n_sub, s, xe + s * 32, tlo, thi, A, B);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) { if (parts == 1) y[i] = a; else atomicAdd(y + i, a); }
}

template <class F> static double timeit(const char* name, double mb, F f) {
    const int reps = 300;
    for (int i = 0; i < 20; ++i) f(i);
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < reps; ++i) f(i);
    CK(cudaDeviceSynchronize());
    double us = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / reps;
    printf("  %-34s %7.1f us   %6.0f GB/s\n", name, us, mb / us * 1e3 / 1e3 * 1e3 / 1e3);
    return us;
}
int main(int argc, char** argv) {
    int device = argc > 1 ? atoi(argv[1]) : 1, nslot = 1200;
    CK(cudaSetDevice(device));
    const size_t slot = 3200000;                              // big enough for every layout tested
    uint8_t* slots; int* sidx; float *x, *y;
    CK(cudaMalloc(&slots, nslot * slot)); CK(cudaMalloc(&sidx, 400 * TOPE * sizeof(int)));
    CK(cudaMalloc(&x, 25600 * sizeof(float))); CK(cudaMalloc(&y, 25600 * sizeof(float)));
    {
        std::vector<uint8_t> h(64 << 20); uint64_t r = 88172645463325252ull;
        for (auto& b : h) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; b = (uint8_t)(r >> 24); }
        for (size_t o = 0; o < nslot * slot; o += h.size()) CK(cudaMemcpy(slots + o, h.data(), std::min(h.size(), nslot * slot - o), cudaMemcpyHostToDevice));
        std::vector<int> si(400 * TOPE); for (auto& v : si) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; v = (int)((r >> 20) % nslot); }
        CK(cudaMemcpy(sidx, si.data(), si.size() * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<float> hx(25600, 0.01f); CK(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    const uint64_t tlo = 0x0f0d0b0907050301ull, thi = 0xf1f3f5f7f9fbfdffull;
#define GU(TY) { const size_t rb = q4_row_bytes(TY, 2560); const double mb = 10.0 * 640 * rb / 1e6; \
        timeit(#TY " gate/up warp per row", mb, [&](int i) { k_v0<TY><<<800, 256>>>(slots, sidx + i * TOPE, slot, rb, 80, 640, x, 0, y); }); \
        timeit(#TY " gate/up depth 1", mb, [&](int i) { k_v1<TY><<<2400, 256>>>(slots, sidx + i * TOPE, slot, rb, 80, 640, 3, x, 0, y); }); }
    printf("gate or up: 10 experts x 640 rows x 2560\n");
    GU(Q4T_IQ2XS) GU(Q4T_IQ2S) GU(Q4T_IQ3XXS) GU(Q4T_IQ3S)
    timeit("N4 gate/up 1 warp per row", 10.0 * 640 * 1600 / 1e6, [&](int i) { k_n4<<<800, 256>>>(slots, sidx + i * TOPE, slot, 1600, 80, 640, 1, x, 0, y, tlo, thi, 0.125f, 0.25f); });
    timeit("N4 gate/up 3 warps per row", 10.0 * 640 * 1600 / 1e6, [&](int i) { k_n4<<<2400, 256>>>(slots, sidx + i * TOPE, slot, 1600, 80, 640, 3, x, 0, y, tlo, thi, 0.125f, 0.25f); });
    printf("down: 10 experts x 2560 rows x 640\n");
    { const size_t rb = q4_row_bytes(Q4T_IQ4NL, 640); const double mb = 10.0 * 2560 * rb / 1e6;
      timeit("IQ4NL down warp per row", mb, [&](int i) { k_v0<Q4T_IQ4NL><<<3200, 256>>>(slots, sidx + i * TOPE, slot, rb, 20, 2560, x, 640, y); }); }
    timeit("N4 down warp per row", 10.0 * 2560 * 400 / 1e6, [&](int i) { k_n4<<<3200, 256>>>(slots, sidx + i * TOPE, slot, 400, 20, 2560, 1, x, 640, y, tlo, thi, 1.f, 0.f); });
    return 0;
}
