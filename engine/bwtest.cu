// How fast can the GPU stream a buffer of a given size in one kernel? (cold in L2: offsets rotate over 1 GB)
#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const float4* p, size_t n4, float* out) {
    float4 a = make_float4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        float4 v = __ldg(p + i); a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (a.x + a.y + a.z + a.w == 123.456f) out[0] = a.x;
}
int main() {
    const size_t TOT = 1ull << 30;
    char* buf; float* out;
    cudaMalloc(&buf, TOT); cudaMalloc(&out, 64); cudaMemset(buf, 0, TOT);
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    size_t sizes[] = {2u << 20, 4608u << 10, 7400u << 10, 10u << 20, 17700u << 10, 64u << 20, 417u << 20};
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (size_t sz : sizes) {
        size_t n4 = sz / 16;
        int blocks = (int)std::min<size_t>((n4 + 255) / 256, (size_t)sms * 8);
        int reps = sz > (100u << 20) ? 20 : 400;
        size_t nslots = TOT / sz;
        for (int w = 0; w < 10; ++w) rd<<<blocks, 256>>>((const float4*)(buf + (w % nslots) * sz), n4, out);
        cudaEventRecord(a);
        for (int r = 0; r < reps; ++r) rd<<<blocks, 256>>>((const float4*)(buf + (r % nslots) * sz), n4, out);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        double us = ms * 1000 / reps;
        printf("%8.1f MB: %7.1f us/kernel, %6.0f GB/s\n", sz / 1048576.0, us, sz / us / 1000.0);
    }
    return 0;
}
