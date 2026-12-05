// Cold cache version of dense_bench.cu. The RTX 4090 has a 72 MB L2 cache, so timing one 48 MiB matrix over and over
// (dense_bench.cu) measured the cache, not the memory. Here the matrix is copied until it fills about 3 GB and every
// launch reads a different copy, the way a real forward pass walks through the model.
// Kernel shapes compared for one token (Q4_K, repacked 152 byte blocks):
//   A  one warp per row, grid sized to the rows (what q5_engine.cu uses now)
//   B  persistent grid: a fixed number of warps, each walks down its share of the rows one after another
//   C  one warp works on RW rows at once (inputs loaded once per block column)
// Usage: dense_cold FILE ROWS COLS [device]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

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
static const int BS = 152;

__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ rp, const float* __restrict__ x, const float* __restrict__ sx, int NB, int lane) {
    const int k = lane >> 3, i0 = (lane & 7) * 4;
    float acc = 0.f, mac = 0.f;
    for (int b = 0; b < NB; b++) {
        const uint8_t* bp = rp + (size_t)b * BS;
        const uint32_t w = *(const uint32_t*)(bp + lane * 4);
        const float d = *(const float*)(bp + 144);
        const float s0 = d * bp[128 + 2 * k], s1 = d * bp[129 + 2 * k];
        const float* xt = x + b * 256 + k * 64 + i0;
        for (int j = 0; j < 4; j++) { const uint32_t q = (w >> (8 * j)) & 255; acc += s0 * (q & 15) * xt[j] + s1 * (q >> 4) * xt[32 + j]; }
        if (lane < 8) mac += *(const float*)(bp + 148) * bp[136 + lane] * sx[b * 8 + lane];
    }
    float v = acc - mac;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__global__ void k_a(const uint8_t* W, const float* x, const float* sx, float* y, int R, int NB) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= R) return;
    const float v = row_dot(W + (size_t)row * NB * BS, x, sx, NB, lane);
    if (lane == 0) y[row] = v;
}
__global__ void k_b(const uint8_t* W, const float* x, const float* sx, float* y, int R, int NB) {
    const int wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, NW = gridDim.x * (blockDim.x >> 5);
    for (int row = wp; row < R; row += NW) {
        const float v = row_dot(W + (size_t)row * NB * BS, x, sx, NB, lane);
        if (lane == 0) y[row] = v;
    }
}
template <int RW>
__global__ void k_c(const uint8_t* __restrict__ W, const float* __restrict__ x, const float* __restrict__ sx, float* y, int R, int NB) {
    const int wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, NW = gridDim.x * (blockDim.x >> 5);
    const int k = lane >> 3, i0 = (lane & 7) * 4;
    for (int r0 = wp * RW; r0 < R; r0 += NW * RW) {
        const int nr = R - r0 < RW ? R - r0 : RW;
        float acc[RW];
        for (int r = 0; r < RW; r++) acc[r] = 0.f;
        for (int b = 0; b < NB; b++) {
            const float* xt = x + b * 256 + k * 64 + i0;
            const float x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3], x4 = xt[32], x5 = xt[33], x6 = xt[34], x7 = xt[35];
            const float sxr = lane < 8 ? sx[b * 8 + lane] : 0.f;
            for (int r = 0; r < nr; r++) {
                const uint8_t* bp = W + ((size_t)(r0 + r) * NB + b) * BS;
                const uint32_t w = *(const uint32_t*)(bp + lane * 4);
                const float d = *(const float*)(bp + 144);
                const float s0 = d * bp[128 + 2 * k], s1 = d * bp[129 + 2 * k];
                const float mm = lane < 8 ? *(const float*)(bp + 148) * bp[136 + lane] : 0.f;
                acc[r] += s0 * ((w & 15) * x0 + ((w >> 8) & 15) * x1 + ((w >> 16) & 15) * x2 + ((w >> 24) & 15) * x3)
                        + s1 * (((w >> 4) & 15) * x4 + ((w >> 12) & 15) * x5 + ((w >> 20) & 15) * x6 + (w >> 28) * x7) - mm * sxr;
            }
        }
        for (int r = 0; r < nr; r++) {
            float v = acc[r];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[r0 + r] = v;
        }
    }
}

// the plain memory limit: read every byte once and add it up, nothing else
__global__ void k_raw(const uint64_t* p, size_t n, unsigned long long* out) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    unsigned long long s = 0;
    for (size_t k = tid; k < n; k += nt) s += p[k];
    if (s == 0x123456789abcdefull) out[0] = s;
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: dense_cold FILE ROWS COLS [device]\n"); return 1; }
    const int R = atoi(argv[2]), C = atoi(argv[3]), NB = C / 256;
    if (cudaSetDevice(argc > 4 ? atoi(argv[4]) : 0) != cudaSuccess) { printf("no such CUDA device\n"); return 1; }
    const size_t nblk = (size_t)R * NB, sz = nblk * BS;
    std::vector<uint8_t> src(nblk * 144), rep(sz);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(src.data(), 1, src.size(), f) != src.size()) { printf("cannot read %s\n", argv[1]); return 1; }
    fclose(f);
    for (size_t i = 0; i < nblk; i++) {
        const uint8_t* s = src.data() + i * 144; uint8_t* d = rep.data() + i * BS;
        memcpy(d, s + 16, 128);
        for (int j = 0; j < 8; j++) scale_min(j, s + 4, d + 128 + j, d + 136 + j);
        float dd = h2f(s[0] | (s[1] << 8)), dm = h2f(s[2] | (s[3] << 8));
        memcpy(d + 144, &dd, 4); memcpy(d + 148, &dm, 4);
    }
    const int NC = (int)(3000000000ull / sz);
    std::vector<float> x(C), sx(C / 32);
    uint32_t seed = 12345;
    for (auto& v : x) { seed = seed * 1664525u + 1013904223u; v = ((seed >> 8) & 0xFFFF) / 32768.f - 1.f; }
    for (int c = 0; c < C / 32; c++) { float s = 0; for (int l = 0; l < 32; l++) s += x[c * 32 + l]; sx[c] = s; }
    uint8_t* dW; float *dx, *dsx, *dy, *dy2;
    cudaMalloc(&dW, sz * NC); cudaMalloc(&dx, C * 4); cudaMalloc(&dsx, C / 8); cudaMalloc(&dy, (size_t)R * 4); cudaMalloc(&dy2, (size_t)R * 4);
    for (int c = 0; c < NC; c++) cudaMemcpy(dW + (size_t)c * sz, rep.data(), sz, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), C * 4, cudaMemcpyHostToDevice); cudaMemcpy(dsx, sx.data(), C / 8, cudaMemcpyHostToDevice);
    printf("%d rows x %d cols, %.1f MiB stored, %d copies (%.2f GB), one launch per copy\n", R, C, src.size() / 1048576.0, NC, sz * NC / 1e9);
    std::vector<float> ya(R), yb(R);
    k_a<<<(R + 7) / 8, 256>>>(dW, dx, dsx, dy, R, NB); cudaMemcpy(ya.data(), dy, R * 4, cudaMemcpyDeviceToHost);
    #define TIME(label, ...) { \
        for (int c = 0; c < NC; c++) { const uint8_t* Wc = dW + (size_t)c * sz; __VA_ARGS__; } \
        cudaDeviceSynchronize(); cudaMemcpy(yb.data(), dy2, R * 4, cudaMemcpyDeviceToHost); \
        double dm = 0; for (int i = 0; i < R; i++) dm = fmax(dm, fabs((double)ya[i] - yb[i])); \
        auto t0 = std::chrono::high_resolution_clock::now(); \
        for (int rr = 0; rr < 5; rr++) for (int c = 0; c < NC; c++) { const uint8_t* Wc = dW + (size_t)c * sz; __VA_ARGS__; } \
        cudaDeviceSynchronize(); \
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / (5 * NC); \
        printf("%-34s %.4f ms per matrix   %4.0f GB/s of stored weights   (max difference from A %.1e)\n", label, ms, src.size() / 1e9 / (ms / 1e3), dm); }
    TIME("A  warp per row", k_a<<<(R + 7) / 8, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("B  persistent, 128 blocks", k_b<<<128, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("B  persistent, 256 blocks", k_b<<<256, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("B  persistent, 512 blocks", k_b<<<512, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("B  persistent, 1024 blocks", k_b<<<1024, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("C  2 rows at once, 512 blocks", k_c<2><<<512, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("C  4 rows at once, 256 blocks", k_c<4><<<256, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("C  4 rows at once, 512 blocks", k_c<4><<<512, 256>>>(Wc, dx, dsx, dy2, R, NB))
    TIME("C  8 rows at once, 256 blocks", k_c<8><<<256, 256>>>(Wc, dx, dsx, dy2, R, NB))
    unsigned long long* dout; cudaMalloc(&dout, 8);
    for (int blocks = 1024; blocks <= 16384; blocks *= 4) {
        k_raw<<<blocks, 256>>>((const uint64_t*)dW, sz * NC / 8, dout); cudaDeviceSynchronize();
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 5; i++) k_raw<<<blocks, 256>>>((const uint64_t*)dW, sz * NC / 8, dout);
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / 5;
        printf("plain read of all %.2f GB with %5d blocks: %.2f ms   %4.0f GB/s\n", sz * NC / 1e9, blocks, ms, sz * NC / 1e9 / (ms / 1e3));
    }
    return 0;
}
