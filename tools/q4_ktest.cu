// Unit test of engine/q4_kernels.inc against gguf-py (vectors from tools/q4_kt_dump.py), plus a speed line per format.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../engine/q4_kernels.inc"

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "..\\logs\\q4kt\\";
    const char* names[] = {"iq3s", "iq3xxs", "iq2s", "iq2xs", "iq4nl", "q8", "q6k", "f32"};
    int bad = 0;
    for (const char* nm : names) {
        FILE* f = fopen((dir + nm + ".bin").c_str(), "rb");
        if (!f) { printf("%-7s missing\n", nm); ++bad; continue; }
        int h[4]; fread(h, 4, 4, f);
        int ty = h[0], rows = h[1], K = h[2]; size_t rb = h[3];
        std::vector<uint8_t> raw(rb * rows); std::vector<float> x(K), y(rows), got(rows);
        fread(raw.data(), 1, raw.size(), f); fread(x.data(), 4, K, f); fread(y.data(), 4, rows, f); fclose(f);
        if (rb != q4_row_bytes(ty, K)) { printf("%-7s row bytes %zu, kernel expects %zu\n", nm, rb, q4_row_bytes(ty, K)); ++bad; continue; }
        uint8_t* dW; float *dx, *dy;
        cudaMalloc(&dW, raw.size()); cudaMalloc(&dx, K * 4); cudaMalloc(&dy, rows * 4);
        cudaMemcpy(dW, raw.data(), raw.size(), cudaMemcpyHostToDevice); cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
        q4_matvec(0, ty, dW, rows, K, dx, dy);
        cudaError_t e = cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dy, rows * 4, cudaMemcpyDeviceToHost);
        double md = 0, my = 0;
        for (int i = 0; i < rows; ++i) { md = fmax(md, fabs((double)got[i] - y[i])); my = fmax(my, fabs((double)y[i])); }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) q4_matvec(0, ty, dW, rows, K, dx, dy);
        cudaDeviceSynchronize();
        double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 200 * 1e6;
        bool ok = e == cudaSuccess && md <= 2e-4 * my;
        printf("%-7s type %2d  %4d x %4d  max |diff| %.2e (max |y| %.2e)  %s   %.1f us per matvec, %.0f GB/s\n", nm, ty, rows, K, md, my,
               ok ? "OK" : "FAIL", us, raw.size() / us / 1e3);
        bad += !ok;
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }
    printf(bad ? "RESULT: %d FAILED\n" : "RESULT: all formats match\n", bad);
    return bad;
}
