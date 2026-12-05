// Make or break number for a dense native engine: how fast can one Q4_K weight matrix be applied to T token vectors
// in one pass? y[t] = W x[t], W read once from VRAM. Weights are repacked at load into 152 byte blocks (128 bytes of
// 4 bit codes, 8 scales, 8 mins, d, dmin) so a warp can work on one row with one 32 bit load per lane per block.
// Usage: dense_bench FILE ROWS COLS [device]      (FILE = raw Q4_K tensor bytes, see tools/dense_extract.py)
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

template <int T>
__global__ void k_q4k(const uint8_t* __restrict__ W, const float* __restrict__ x, const float* __restrict__ sx,
                      float* y, int R, int NB, int C) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= R) return;
    const uint8_t* rp = W + (size_t)row * NB * BS;
    const int k = lane >> 3, i0 = (lane & 7) * 4;          // this lane: sub block pair k, weights i0..i0+3
    float acc[T], mac[T];
    for (int t = 0; t < T; t++) acc[t] = mac[t] = 0.f;
    for (int b = 0; b < NB; b++) {
        const uint8_t* bp = rp + (size_t)b * BS;
        const uint32_t w = *(const uint32_t*)(bp + lane * 4);
        const float d = *(const float*)(bp + 144);
        const float s0 = d * bp[128 + 2 * k], s1 = d * bp[129 + 2 * k];
        const float* xb = x + b * 256 + k * 64 + i0;
        float lo[4], hi[4];
        for (int j = 0; j < 4; j++) { const uint32_t q = (w >> (8 * j)) & 255; lo[j] = s0 * (q & 15); hi[j] = s1 * (q >> 4); }
        for (int t = 0; t < T; t++) {
            const float* xt = xb + (size_t)t * C;
            acc[t] += lo[0] * xt[0] + lo[1] * xt[1] + lo[2] * xt[2] + lo[3] * xt[3]
                    + hi[0] * xt[32] + hi[1] * xt[33] + hi[2] * xt[34] + hi[3] * xt[35];
        }
        if (lane < 8) {
            const float mm = *(const float*)(bp + 148) * bp[136 + lane];
            for (int t = 0; t < T; t++) mac[t] += mm * sx[(size_t)t * (C / 32) + b * 8 + lane];
        }
    }
    for (int t = 0; t < T; t++) {
        float v = acc[t] - mac[t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) y[(size_t)t * R + row] = v;
    }
}

// Version 2: one warp works on RW rows at a time. A lane always needs the same 8 inputs per token for a given block
// column, whatever the row, so they are loaded into registers once per block column and reused for all RW rows.
template <int T, int RW>
__global__ void k_q4k_v2(const uint8_t* __restrict__ W, const float* __restrict__ x, const float* __restrict__ sx,
                         float* y, int R, int NB, int C) {
    const int wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, r0 = wp * RW;
    if (r0 >= R) return;
    const int nr = R - r0 < RW ? R - r0 : RW;
    const int k = lane >> 3, i0 = (lane & 7) * 4;
    float acc[RW][T];
    for (int r = 0; r < RW; r++) for (int t = 0; t < T; t++) acc[r][t] = 0.f;
    for (int b = 0; b < NB; b++) {
        float xr[T][8], sxr[T];
        for (int t = 0; t < T; t++) {
            const float* xt = x + (size_t)t * C + b * 256 + k * 64 + i0;
            xr[t][0] = xt[0]; xr[t][1] = xt[1]; xr[t][2] = xt[2]; xr[t][3] = xt[3];
            xr[t][4] = xt[32]; xr[t][5] = xt[33]; xr[t][6] = xt[34]; xr[t][7] = xt[35];
            sxr[t] = lane < 8 ? sx[(size_t)t * (C / 32) + b * 8 + lane] : 0.f;
        }
        for (int r = 0; r < nr; r++) {
            const uint8_t* bp = W + ((size_t)(r0 + r) * NB + b) * BS;
            const uint32_t w = *(const uint32_t*)(bp + lane * 4);
            const float d = *(const float*)(bp + 144);
            const float s0 = d * bp[128 + 2 * k], s1 = d * bp[129 + 2 * k];
            float lo[4], hi[4];
            for (int j = 0; j < 4; j++) { const uint32_t q = (w >> (8 * j)) & 255; lo[j] = s0 * (q & 15); hi[j] = s1 * (q >> 4); }
            const float mm = lane < 8 ? *(const float*)(bp + 148) * bp[136 + lane] : 0.f;
            for (int t = 0; t < T; t++)
                acc[r][t] += lo[0] * xr[t][0] + lo[1] * xr[t][1] + lo[2] * xr[t][2] + lo[3] * xr[t][3]
                           + hi[0] * xr[t][4] + hi[1] * xr[t][5] + hi[2] * xr[t][6] + hi[3] * xr[t][7] - mm * sxr[t];
        }
    }
    for (int r = 0; r < nr; r++) for (int t = 0; t < T; t++) {
        float v = acc[r][t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) y[(size_t)t * R + r0 + r] = v;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: dense_bench FILE ROWS COLS [device]\n"); return 1; }
    const int R = atoi(argv[2]), C = atoi(argv[3]), NB = C / 256, TMAX = 8;
    if (cudaSetDevice(argc > 4 ? atoi(argv[4]) : 0) != cudaSuccess) { printf("no such CUDA device\n"); return 1; }
    cudaDeviceProp pr; int dev; cudaGetDevice(&dev); cudaGetDeviceProperties(&pr, dev);
    const size_t nblk = (size_t)R * NB;
    std::vector<uint8_t> src(nblk * 144), rep(nblk * BS);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(src.data(), 1, src.size(), f) != src.size()) { printf("cannot read %zu bytes from %s\n", src.size(), argv[1]); return 1; }
    fclose(f);
    for (size_t i = 0; i < nblk; i++) {
        const uint8_t* s = src.data() + i * 144; uint8_t* d = rep.data() + i * BS;
        memcpy(d, s + 16, 128);
        for (int j = 0; j < 8; j++) scale_min(j, s + 4, d + 128 + j, d + 136 + j);
        float dd = h2f(s[0] | (s[1] << 8)), dm = h2f(s[2] | (s[3] << 8));
        memcpy(d + 144, &dd, 4); memcpy(d + 148, &dm, 4);
    }
    std::vector<float> x((size_t)TMAX * C), sx((size_t)TMAX * (C / 32));
    uint32_t seed = 12345;
    for (auto& v : x) { seed = seed * 1664525u + 1013904223u; v = ((seed >> 8) & 0xFFFF) / 32768.f - 1.f; }
    for (int t = 0; t < TMAX; t++) for (int c = 0; c < C / 32; c++) { float s = 0; for (int l = 0; l < 32; l++) s += x[(size_t)t * C + c * 32 + l]; sx[(size_t)t * (C / 32) + c] = s; }
    uint8_t* dW; float *dx, *dsx, *dy;
    cudaMalloc(&dW, rep.size()); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dsx, sx.size() * 4); cudaMalloc(&dy, (size_t)TMAX * R * 4);
    cudaMemcpy(dW, rep.data(), rep.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsx, sx.data(), sx.size() * 4, cudaMemcpyHostToDevice);
    printf("%s: %d rows x %d cols, %.1f MiB as stored (%.1f MiB repacked) on %s\n", argv[1], R, C, src.size() / 1048576.0, rep.size() / 1048576.0, pr.name);

    // correctness: three rows of token 0 and one of token 7 against a plain CPU dequantization
    const int grid = (R + 7) / 8;
    k_q4k<8><<<grid, 256>>>(dW, dx, dsx, dy, R, NB, C);
    std::vector<float> y((size_t)TMAX * R);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0;
    const int rows[4] = {0, 1, R / 2, R - 1}, toks[4] = {0, 0, 7, 0};
    for (int c = 0; c < 4; c++) {
        const int r = rows[c], t = toks[c]; double ref = 0, mag = 0;
        for (int b = 0; b < NB; b++) {
            const uint8_t* s = src.data() + ((size_t)r * NB + b) * 144; const uint8_t* q = s + 16;
            const float d = h2f(s[0] | (s[1] << 8)), dm = h2f(s[2] | (s[3] << 8));
            for (int j = 0; j < 8; j += 2) {
                uint8_t sc, mn, sc2, mn2; scale_min(j, s + 4, &sc, &mn); scale_min(j + 1, s + 4, &sc2, &mn2);
                for (int l = 0; l < 32; l++) {
                    const float w0 = d * sc * (q[l] & 15) - dm * mn, w1 = d * sc2 * (q[l] >> 4) - dm * mn2;
                    const float x0 = x[(size_t)t * C + b * 256 + j * 32 + l], x1 = x[(size_t)t * C + b * 256 + (j + 1) * 32 + l];
                    ref += (double)w0 * x0 + (double)w1 * x1; mag += fabs((double)w0 * x0) + fabs((double)w1 * x1);
                }
                q += 32;
            }
        }
        const double err = fabs(ref - y[(size_t)t * R + r]) / (mag + 1e-30);
        if (err > worst) worst = err;
    }
    printf("check against CPU: worst error %.2e of the summed magnitudes (%s)\n", worst, worst < 1e-5 ? "ok" : "WRONG");

    #define RUN(TT) { \
        for (int i = 0; i < 20; i++) k_q4k<TT><<<grid, 256>>>(dW, dx, dsx, dy, R, NB, C); \
        cudaDeviceSynchronize(); auto t0 = std::chrono::high_resolution_clock::now(); const int N = 200; \
        for (int i = 0; i < N; i++) k_q4k<TT><<<grid, 256>>>(dW, dx, dsx, dy, R, NB, C); \
        cudaDeviceSynchronize(); \
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / N; \
        printf("T=%d  %.4f ms per pass   %.0f GB/s of stored weights   %.4f ms per token\n", TT, ms, src.size() / 1e9 / (ms / 1e3), ms / TT); }
    RUN(1) RUN(2) RUN(4) RUN(8)

    // version 2, with a check that it gives the same numbers as version 1
    std::vector<float> y2((size_t)TMAX * R);
    k_q4k_v2<8, 4><<<(R / 4 + 7) / 8 + 1, 256>>>(dW, dx, dsx, dy, R, NB, C);
    cudaMemcpy(y2.data(), dy, y2.size() * 4, cudaMemcpyDeviceToHost);
    double dmax = 0, ymax = 0;
    for (size_t i = 0; i < y.size(); i++) { dmax = fmax(dmax, fabs((double)y[i] - y2[i])); ymax = fmax(ymax, fabs((double)y[i])); }
    printf("version 2 against version 1: largest difference %.2e (largest value %.2e)\n", dmax, ymax);
    #define RUN2(TT, RW) { \
        const int g2 = ((R + RW - 1) / RW + 7) / 8; \
        for (int i = 0; i < 20; i++) k_q4k_v2<TT, RW><<<g2, 256>>>(dW, dx, dsx, dy, R, NB, C); \
        cudaDeviceSynchronize(); auto t0 = std::chrono::high_resolution_clock::now(); const int N = 200; \
        for (int i = 0; i < N; i++) k_q4k_v2<TT, RW><<<g2, 256>>>(dW, dx, dsx, dy, R, NB, C); \
        cudaDeviceSynchronize(); \
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / N; \
        printf("v2 T=%d rows per warp %2d  %.4f ms per pass   %.0f GB/s   %.4f ms per token\n", TT, RW, ms, src.size() / 1e9 / (ms / 1e3), ms / TT); }
    RUN2(1, 8) RUN2(1, 16) RUN2(2, 8) RUN2(2, 16) RUN2(4, 4) RUN2(4, 8) RUN2(4, 16) RUN2(8, 4) RUN2(8, 8)
    return 0;
}
