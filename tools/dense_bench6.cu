// Q6_K version of dense_bench.cu: y[t] = W x[t] for T tokens in one pass, W in its stored 210 byte blocks
// (ql[128] low 4 bits, qh[64] high 2 bits, 16 signed scales, d as fp16). No repacking: any wider layout would add
// memory traffic, and this kernel is limited by memory.
// Each weight is d * scale * (q - 32). The "- 32" part is the same for every row, so it is taken from 16 wide sums
// of the inputs (sx16) instead of being applied per weight.
// Usage: dense_bench6 FILE ROWS COLS [device]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) { if (!m) u = s << 31; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; u = (s << 31) | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) u = (s << 31) | 0x7F800000 | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static const int BS = 210;

// one warp works on RW rows; lane l owns weights l, l+32, l+64, l+96 of each half block
template <int T, int RW>
__global__ void k_q6k(const uint8_t* __restrict__ W, const float* __restrict__ x, const float* __restrict__ sx16,
                      float* y, int R, int NB, int C) {
    const int wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, r0 = wp * RW;
    if (r0 >= R) return;
    const int nr = R - r0 < RW ? R - r0 : RW, is = lane >> 4;
    float acc[RW][T];
    for (int r = 0; r < RW; r++) for (int t = 0; t < T; t++) acc[r][t] = 0.f;
    for (int b = 0; b < NB; b++) {
        float xr[T][8], sxr[T];
        for (int t = 0; t < T; t++) {
            const float* xt = x + (size_t)t * C + b * 256 + lane;
            for (int j = 0; j < 8; j++) xr[t][j] = xt[j * 32];
            sxr[t] = lane < 16 ? sx16[(size_t)t * (C / 16) + b * 16 + lane] : 0.f;
        }
        for (int r = 0; r < nr; r++) {
            const uint8_t* bp = W + ((size_t)(r0 + r) * NB + b) * BS;
            const float d = __half2float(*(const __half*)(bp + 208));
            const int8_t* sc = (const int8_t*)(bp + 192);
            float w[8];
            for (int hf = 0; hf < 2; hf++) {
                const uint32_t a = bp[hf * 64 + lane], c = bp[hf * 64 + 32 + lane], h = bp[128 + hf * 32 + lane];
                const int8_t* s = sc + hf * 8 + is;
                w[hf * 4 + 0] = d * s[0] * (float)((a & 15) | ((h & 3) << 4));
                w[hf * 4 + 1] = d * s[2] * (float)((c & 15) | (((h >> 2) & 3) << 4));
                w[hf * 4 + 2] = d * s[4] * (float)((a >> 4) | (((h >> 4) & 3) << 4));
                w[hf * 4 + 3] = d * s[6] * (float)((c >> 4) | (((h >> 6) & 3) << 4));
            }
            const float off = lane < 16 ? 32.f * d * sc[lane] : 0.f;
            for (int t = 0; t < T; t++)
                acc[r][t] += w[0] * xr[t][0] + w[1] * xr[t][1] + w[2] * xr[t][2] + w[3] * xr[t][3]
                           + w[4] * xr[t][4] + w[5] * xr[t][5] + w[6] * xr[t][6] + w[7] * xr[t][7] - off * sxr[t];
        }
    }
    for (int r = 0; r < nr; r++) for (int t = 0; t < T; t++) {
        float v = acc[r][t];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) y[(size_t)t * R + r0 + r] = v;
    }
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("usage: dense_bench6 FILE ROWS COLS [device]\n"); return 1; }
    const int R = atoi(argv[2]), C = atoi(argv[3]), NB = C / 256, TMAX = 8;
    if (cudaSetDevice(argc > 4 ? atoi(argv[4]) : 0) != cudaSuccess) { printf("no such CUDA device\n"); return 1; }
    cudaDeviceProp pr; int dev; cudaGetDevice(&dev); cudaGetDeviceProperties(&pr, dev);
    const size_t nblk = (size_t)R * NB;
    std::vector<uint8_t> src(nblk * BS + 64);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(src.data(), 1, nblk * BS, f) != nblk * BS) { printf("cannot read %zu bytes from %s\n", nblk * BS, argv[1]); return 1; }
    fclose(f);
    std::vector<float> x((size_t)TMAX * C), sx((size_t)TMAX * (C / 16));
    uint32_t seed = 12345;
    for (auto& v : x) { seed = seed * 1664525u + 1013904223u; v = ((seed >> 8) & 0xFFFF) / 32768.f - 1.f; }
    for (int t = 0; t < TMAX; t++) for (int c = 0; c < C / 16; c++) { float s = 0; for (int l = 0; l < 16; l++) s += x[(size_t)t * C + c * 16 + l]; sx[(size_t)t * (C / 16) + c] = s; }
    uint8_t* dW; float *dx, *dsx, *dy;
    cudaMalloc(&dW, src.size()); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dsx, sx.size() * 4); cudaMalloc(&dy, (size_t)TMAX * R * 4);
    cudaMemcpy(dW, src.data(), src.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsx, sx.data(), sx.size() * 4, cudaMemcpyHostToDevice);
    printf("%s: %d rows x %d cols, Q6_K, %.1f MiB on %s\n", argv[1], R, C, nblk * BS / 1048576.0, pr.name);

    k_q6k<8, 4><<<((R + 3) / 4 + 7) / 8, 256>>>(dW, dx, dsx, dy, R, NB, C);
    std::vector<float> y((size_t)TMAX * R);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0;
    const int rows[4] = {0, 1, R / 2, R - 1}, toks[4] = {0, 0, 7, 3};
    for (int c = 0; c < 4; c++) {
        const int r = rows[c], t = toks[c]; double ref = 0, mag = 0;
        for (int b = 0; b < NB; b++) {
            const uint8_t* s = src.data() + ((size_t)r * NB + b) * BS;
            const uint8_t *ql = s, *qh = s + 128; const int8_t* sc = (const int8_t*)(s + 192);
            const float d = h2f(s[208] | (s[209] << 8));
            const float* xx = x.data() + (size_t)t * C + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32, q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32, q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    const double w[4] = {(double)d * sc[is] * q1, (double)d * sc[is + 2] * q2, (double)d * sc[is + 4] * q3, (double)d * sc[is + 6] * q4};
                    for (int j = 0; j < 4; j++) { ref += w[j] * xx[n + l + j * 32]; mag += fabs(w[j] * xx[n + l + j * 32]); }
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        const double err = fabs(ref - y[(size_t)t * R + r]) / (mag + 1e-30);
        if (err > worst) worst = err;
    }
    printf("check against CPU: worst error %.2e of the summed magnitudes (%s)\n", worst, worst < 1e-5 ? "ok" : "WRONG");
    #define RUN(TT, RW) { \
        const int g2 = ((R + RW - 1) / RW + 7) / 8; \
        for (int i = 0; i < 20; i++) k_q6k<TT, RW><<<g2, 256>>>(dW, dx, dsx, dy, R, NB, C); \
        cudaDeviceSynchronize(); auto t0 = std::chrono::high_resolution_clock::now(); const int N = 200; \
        for (int i = 0; i < N; i++) k_q6k<TT, RW><<<g2, 256>>>(dW, dx, dsx, dy, R, NB, C); \
        cudaDeviceSynchronize(); \
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / N; \
        printf("T=%d rows per warp %2d  %.4f ms per pass   %.0f GB/s   %.4f ms per token\n", TT, RW, ms, nblk * BS / 1e9 / (ms / 1e3), ms / TT); }
    RUN(1, 1) RUN(1, 2) RUN(1, 4) RUN(2, 4) RUN(2, 8) RUN(4, 4) RUN(4, 8) RUN(8, 4)
    return 0;
}
