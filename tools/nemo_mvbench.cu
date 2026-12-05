// Kernel layouts for a 4 bit (NVFP4) matrix times 1 or 8 token vectors, timed cold: ten different matrices of the
// model (the state space input projections, 18560 x 4096 each, 428 MB together) are used in turn, so nothing is read
// from the card's cache. Answers: what does an extra token in a pass have to cost?
//   V0  one warp per row, float inputs (what the engine does now)
//   V1  one warp per row, 8 bit inputs, weights to signed bytes in registers, four way integer dot product
//   V2  one lane per row (a block of 256 threads takes 256 rows), 8 bit inputs held in shared memory, same arithmetic
// usage: nemo_mvbench MANIFEST [device]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
static const int COLS = 4096, MAXB = 8;
__device__ __forceinline__ float ue4m3(uint32_t x) {
    const uint32_t e = (x >> 3) & 15, m = x & 7;
    if (x == 0 || x == 0x7F) return 0.f;
    return e == 0 ? (float)m * (1.f / 1024.f) : __uint_as_float(((e + 119) << 23) | (m << 20));
}
__device__ __forceinline__ float e2m1(uint32_t n) { const float mag = (float)((uint32_t)(0x0C08060403020100ull >> (8 * (n & 7))) & 0xFF); return (n & 8) ? -mag : mag; }
// four 4 bit codes (one per byte) -> four signed bytes: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives
__device__ __forceinline__ int dec4(uint32_t c) {
    const uint32_t m = c & 0x07070707u, b0 = m & 0x01010101u, b1 = (m >> 1) & 0x01010101u, b2 = (m >> 2) & 0x01010101u, t1 = b2 & b1;
    const uint32_t v = m + (b2 & b0) + 2 * t1 + 2 * (t1 & b0), sb = ((c >> 3) & 0x01010101u) & (b0 | b1 | b2), mask = sb * 0xFFu;
    return (int)((v ^ mask) + sb);
}
template <int NB> __global__ void k_v0(const uint8_t* W, const float* x, float* y, int rows) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return;
    const uint8_t* rp = W + (size_t)r * (COLS / 64 * 36); const int blk = lane >> 3, wd = lane & 7, s = wd >> 1, j0 = (wd & 1) << 2;
    float a[NB]; for (int t = 0; t < NB; t++) a[t] = 0.f;
    for (int it = 0; it < (COLS >> 8); it++) {
        const uint8_t* bp = rp + (size_t)(it * 4 + blk) * 36; const uint32_t sw = *(const uint32_t*)bp, qw = *(const uint32_t*)(bp + 4 + wd * 4);
        const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const int e0 = (it << 8) + (blk << 6) + (s << 4) + j0; float w[8];
        for (int k = 0; k < 4; k++) { const uint32_t by = (qw >> (8 * k)) & 0xFF; w[k] = sc * e2m1(by & 15); w[k + 4] = sc * e2m1(by >> 4); }
        for (int t = 0; t < NB; t++) { const float* xb = x + (size_t)t * COLS + e0; a[t] += w[0] * xb[0] + w[1] * xb[1] + w[2] * xb[2] + w[3] * xb[3] + w[4] * xb[8] + w[5] * xb[9] + w[6] * xb[10] + w[7] * xb[11]; }
    }
    for (int t = 0; t < NB; t++) { for (int o = 16; o; o >>= 1) a[t] += __shfl_xor_sync(0xffffffff, a[t], o); if (lane == 0) y[(size_t)t * rows + r] = a[t]; }
}
template <int NB> __global__ void k_v1(const uint8_t* W, const signed char* x8, const float* sx, float* y, int rows) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return;
    const uint8_t* rp = W + (size_t)r * (COLS / 64 * 36); const int blk = lane >> 3, wd = lane & 7, s = wd >> 1, j0 = (wd & 1) << 2;
    float a[NB]; for (int t = 0; t < NB; t++) a[t] = 0.f;
    for (int it = 0; it < (COLS >> 8); it++) {
        const uint8_t* bp = rp + (size_t)(it * 4 + blk) * 36; const uint32_t sw = *(const uint32_t*)bp, qw = *(const uint32_t*)(bp + 4 + wd * 4);
        const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const int e0 = (it << 8) + (blk << 6) + (s << 4) + j0;
        const int wl = dec4(qw & 0x0F0F0F0Fu), wh = dec4((qw >> 4) & 0x0F0F0F0Fu);
        for (int t = 0; t < NB; t++) {
            const signed char* xb = x8 + (size_t)t * COLS + e0;
            const int sm = __dp4a(*(const int*)(xb + 8), wh, __dp4a(*(const int*)xb, wl, 0));
            a[t] += sc * sx[t * (COLS >> 5) + (e0 >> 5)] * (float)sm;
        }
    }
    for (int t = 0; t < NB; t++) { for (int o = 16; o; o >>= 1) a[t] += __shfl_xor_sync(0xffffffff, a[t], o); if (lane == 0) y[(size_t)t * rows + r] = a[t]; }
}
template <int NB> __global__ void k_v3(const uint8_t* W, const short* x16, const float* sx, float* y, int rows) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return;
    const uint8_t* rp = W + (size_t)r * (COLS / 64 * 36); const int blk = lane >> 3, wd = lane & 7, s = wd >> 1, j0 = (wd & 1) << 2;
    float a[NB]; for (int t = 0; t < NB; t++) a[t] = 0.f;
    for (int it = 0; it < (COLS >> 8); it++) {
        const uint8_t* bp = rp + (size_t)(it * 4 + blk) * 36; const uint32_t sw = *(const uint32_t*)bp, qw = *(const uint32_t*)(bp + 4 + wd * 4);
        const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const int e0 = (it << 8) + (blk << 6) + (s << 4) + j0;
        const int wl = dec4(qw & 0x0F0F0F0Fu), wh = dec4((qw >> 4) & 0x0F0F0F0Fu);
        for (int t = 0; t < NB; t++) {
            const int* xw = (const int*)(x16 + (size_t)t * COLS + e0);
            const int sm = __dp2a_hi(xw[5], wh, __dp2a_lo(xw[4], wh, __dp2a_hi(xw[1], wl, __dp2a_lo(xw[0], wl, 0))));
            a[t] += sc * sx[t * (COLS >> 5) + (e0 >> 5)] * (float)sm;
        }
    }
    for (int t = 0; t < NB; t++) { for (int o = 16; o; o >>= 1) a[t] += __shfl_xor_sync(0xffffffff, a[t], o); if (lane == 0) y[(size_t)t * rows + r] = a[t]; }
}
__global__ void k_q16(const float* x, short* x16, float* sx) {         // one warp per 32 inputs: scale = max / 32767
    const int i = blockIdx.x * blockDim.x + threadIdx.x; const float v = x[i]; float m = fabsf(v);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    x16[i] = (short)__float2int_rn(m > 0.f ? v * (32767.f / m) : 0.f);
    if ((threadIdx.x & 31) == 0) sx[i >> 5] = m / 32767.f;
}
template <int NB> __global__ void k_v2(const uint8_t* W, const signed char* x8, const float* sx, float* y, int rows) {
    __shared__ int xs[NB * COLS / 4]; __shared__ float ss[NB * COLS / 32];
    for (int i = threadIdx.x; i < NB * COLS / 4; i += blockDim.x) xs[i] = ((const int*)x8)[i];
    for (int i = threadIdx.x; i < NB * COLS / 32; i += blockDim.x) ss[i] = sx[i];
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x; if (r >= rows) return;
    const uint32_t* rp = (const uint32_t*)(W + (size_t)r * (COLS / 64 * 36));
    float a[NB]; for (int t = 0; t < NB; t++) a[t] = 0.f;
    for (int b = 0; b < (COLS >> 6); b++) {
        const uint32_t* bp = rp + b * 9; const uint32_t sw = bp[0];
        for (int s = 0; s < 4; s++) {                                  // a sub block of 16 weights: two words of nibbles
            const float sc = ue4m3((sw >> (8 * s)) & 0xFF); const uint32_t q0 = bp[1 + 2 * s], q1 = bp[2 + 2 * s];
            const int l0 = dec4(q0 & 0x0F0F0F0Fu), h0 = dec4((q0 >> 4) & 0x0F0F0F0Fu), l1 = dec4(q1 & 0x0F0F0F0Fu), h1 = dec4((q1 >> 4) & 0x0F0F0F0Fu);
            const int e4 = (b << 4) + (s << 2);                        // index of the sub block's first input word
            for (int t = 0; t < NB; t++) {
                const int* xw = xs + t * (COLS / 4) + e4;
                const int sm = __dp4a(xw[3], h1, __dp4a(xw[2], h0, __dp4a(xw[1], l1, __dp4a(xw[0], l0, 0))));
                a[t] += sc * ss[t * (COLS >> 5) + (b << 1) + (s >> 1)] * (float)sm;
            }
        }
    }
    for (int t = 0; t < NB; t++) y[(size_t)t * rows + r] = a[t];
}
__global__ void k_q8(const float* x, signed char* x8, float* sx) {     // one warp per 32 inputs: scale = max / 127
    const int i = blockIdx.x * blockDim.x + threadIdx.x; const float v = x[i]; float m = fabsf(v);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    x8[i] = (signed char)__float2int_rn(m > 0.f ? v * (127.f / m) : 0.f);
    if ((threadIdx.x & 31) == 0) sx[i >> 5] = m / 127.f;
}
int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: nemo_mvbench MANIFEST [device]\n"); return 1; }
    CK(cudaSetDevice(argc > 2 ? atoi(argv[2]) : 1));
    std::string model; std::vector<std::pair<unsigned long long, unsigned long long>> ts; int rows = 0;
    { FILE* f = fopen(argv[1], "r"); char line[2048];
      while (f && fgets(line, sizeof line, f)) {
          if (line[0] == 'M') { model = line + 2; while (!model.empty() && (model.back() == '\n' || model.back() == '\r')) model.pop_back(); }
          char nm[512]; int ty, r, c, ne; unsigned long long off, nb;
          if (line[0] == 'T' && sscanf(line + 2, "%511s %d %d %d %d %llu %llu", nm, &ty, &r, &c, &ne, &off, &nb) == 7 && strstr(nm, "ssm_in.weight") && ty == 40 && c == COLS && ts.size() < 10) { ts.push_back({off, nb}); rows = r; }
      }
      if (f) fclose(f); }
    if (ts.empty()) { printf("no matrices found\n"); return 1; }
    std::vector<uint8_t*> W; { FILE* f = fopen(model.c_str(), "rb"); std::vector<uint8_t> buf;
      for (auto& t : ts) { buf.resize(t.second); _fseeki64(f, (long long)t.first, SEEK_SET); fread(buf.data(), 1, t.second, f); uint8_t* d; CK(cudaMalloc(&d, t.second + 64)); CK(cudaMemcpy(d, buf.data(), t.second, cudaMemcpyHostToDevice)); W.push_back(d); }
      fclose(f); }
    std::vector<float> hx((size_t)MAXB * COLS); unsigned s = 12345; for (auto& v : hx) { s = s * 1664525u + 1013904223u; v = ((int)(s >> 8) % 2001 - 1000) / 500.f; }
    float *x, *sx, *y0, *y1, *y2; signed char* x8;
    CK(cudaMalloc(&x, hx.size() * 4)); CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMalloc(&x8, hx.size())); CK(cudaMalloc(&sx, hx.size() / 32 * 4));
    CK(cudaMalloc(&y0, (size_t)MAXB * rows * 4)); CK(cudaMalloc(&y1, (size_t)MAXB * rows * 4)); CK(cudaMalloc(&y2, (size_t)MAXB * rows * 4));
    k_q8<<<MAXB * COLS / 256, 256>>>(x, x8, sx); CK(cudaDeviceSynchronize());
    short* x16; float *sx16, *y3; CK(cudaMalloc(&x16, hx.size() * 2)); CK(cudaMalloc(&sx16, hx.size() / 32 * 4)); CK(cudaMalloc(&y3, (size_t)MAXB * rows * 4));
    k_q16<<<MAXB * COLS / 256, 256>>>(x, x16, sx16); CK(cudaDeviceSynchronize());
    const int NT = (int)W.size(), REP = 4; const double gb = ts[0].second / 1e9;
    printf("%d matrices of %d x %d (%.1f MB each)\n", NT, rows, COLS, ts[0].second / 1e6);
    auto timeit = [&](const char* name, int B, auto&& launch) {
        for (int i = 0; i < NT; i++) launch(i); CK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < REP; r++) for (int i = 0; i < NT; i++) launch(i);
        CK(cudaDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / (REP * NT);
        printf("  %-46s %d token%s: %7.3f ms per matrix (%4.0f GB/s of weights), times 40 = %5.2f ms per pass\n", name, B, B > 1 ? "s" : " ", ms, gb / ms * 1000, ms * 40);
        return ms;
    };
    const int g8 = (rows + 7) / 8, g256 = (rows + 255) / 256;
    timeit("V0 warp per row, float inputs", 1, [&](int i) { k_v0<1><<<g8, 256>>>(W[i], x, y0, rows); });
    timeit("V0 warp per row, float inputs", 8, [&](int i) { k_v0<8><<<g8, 256>>>(W[i], x, y0, rows); });
    timeit("V1 warp per row, 8 bit inputs", 1, [&](int i) { k_v1<1><<<g8, 256>>>(W[i], x8, sx, y1, rows); });
    timeit("V1 warp per row, 8 bit inputs", 8, [&](int i) { k_v1<8><<<g8, 256>>>(W[i], x8, sx, y1, rows); });
    timeit("V2 lane per row, 8 bit inputs in shared memory", 1, [&](int i) { k_v2<1><<<g256, 256>>>(W[i], x8, sx, y2, rows); });
    timeit("V2 lane per row, 8 bit inputs in shared memory", 8, [&](int i) { k_v2<8><<<g256, 256>>>(W[i], x8, sx, y2, rows); });
    for (int B : {1, 2, 4, 8}) {
        if (B == 1) { timeit("V3 warp per row, 16 bit inputs", 1, [&](int i) { k_v3<1><<<g8, 256>>>(W[i], x16, sx16, y3, rows); }); }
        if (B == 2) { timeit("V3 warp per row, 16 bit inputs", 2, [&](int i) { k_v3<2><<<g8, 256>>>(W[i], x16, sx16, y3, rows); }); timeit("V1 warp per row, 8 bit inputs", 2, [&](int i) { k_v1<2><<<g8, 256>>>(W[i], x8, sx, y1, rows); }); }
        if (B == 4) { timeit("V3 warp per row, 16 bit inputs", 4, [&](int i) { k_v3<4><<<g8, 256>>>(W[i], x16, sx16, y3, rows); }); timeit("V1 warp per row, 8 bit inputs", 4, [&](int i) { k_v1<4><<<g8, 256>>>(W[i], x8, sx, y1, rows); }); }
        if (B == 8) { timeit("V3 warp per row, 16 bit inputs", 8, [&](int i) { k_v3<8><<<g8, 256>>>(W[i], x16, sx16, y3, rows); }); }
    }
    { std::vector<float> a3((size_t)MAXB * rows), a0(a3.size()); k_v0<8><<<g8, 256>>>(W[0], x, y0, rows); k_v3<8><<<g8, 256>>>(W[0], x16, sx16, y3, rows); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(a0.data(), y0, a0.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a3.data(), y3, a3.size() * 4, cudaMemcpyDeviceToHost));
      double m0 = 0, e3 = 0; for (size_t i = 0; i < a0.size(); i++) { m0 = std::max(m0, (double)fabsf(a0[i])); e3 = std::max(e3, (double)fabsf(a0[i] - a3[i])); }
      printf("V3 (16 bit inputs) against float: %.3g of the largest output\n", e3 / m0); }
    // do the three agree? (the 8 bit variants differ from float by the rounding of the inputs)
    std::vector<float> a((size_t)MAXB * rows), b(a.size()), c(a.size());
    k_v0<8><<<g8, 256>>>(W[0], x, y0, rows); k_v1<8><<<g8, 256>>>(W[0], x8, sx, y1, rows); k_v2<8><<<g256, 256>>>(W[0], x8, sx, y2, rows); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(c.data(), y2, a.size() * 4, cudaMemcpyDeviceToHost));
    double mx = 0, e1 = 0, e2 = 0, e12 = 0; for (size_t i = 0; i < a.size(); i++) { mx = std::max(mx, (double)fabsf(a[i])); e1 = std::max(e1, (double)fabsf(a[i] - b[i])); e2 = std::max(e2, (double)fabsf(a[i] - c[i])); e12 = std::max(e12, (double)fabsf(b[i] - c[i])); }
    printf("largest output %.4g; V1 against float: %.3g of that; V2 against float: %.3g; V1 against V2: %.3g\n", mx, e1 / mx, e2 / mx, e12 / mx);
    return 0;
}
