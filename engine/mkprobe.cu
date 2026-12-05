// Probe: what does a stage boundary cost on this GPU?
//  (a) one kernel per stage, replayed from a CUDA graph (what the engine does today)
//  (b) one persistent kernel for all stages, with an in-kernel grid barrier between stages
#include <cstdio>
#include <algorithm>
#include <cuda_runtime.h>
__global__ void rd(const float4* p, size_t n4, float* out) {
    float4 a = make_float4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        float4 v = __ldg(p + i); a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (a.x + a.y + a.z + a.w == 123.456f) out[0] = a.x;
}
__device__ __forceinline__ void barrier(volatile unsigned* c, unsigned n) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd((unsigned*)c, 1u); while (*c < n) {} }
    __syncthreads();
}
__global__ void mega(const float4* base, size_t n4, size_t slot4, int nslots, int nst, unsigned* cnt, float* out) {
    float4 a = make_float4(0, 0, 0, 0);
    for (int s = 0; s < nst; ++s) {
        const float4* p = base + (size_t)(s % nslots) * slot4;
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
            float4 v = p[i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        barrier(cnt + s, gridDim.x);
    }
    if (a.x + a.y + a.z + a.w == 123.456f) out[0] = a.x;
}
int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    cudaSetDevice(dev);
    const size_t TOT = 1ull << 30; const int NST = 250, REPS = 20;
    char* buf; float* out; unsigned* cnt;
    cudaMalloc(&buf, TOT); cudaMalloc(&out, 64); cudaMemset(buf, 0, TOT);
    cudaMalloc(&cnt, sizeof(unsigned) * NST * (REPS + 2));
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, dev); printf("%s, %d SMs\n", pr.name, sms);
    size_t sizes[] = {0, 256u << 10, 1u << 20, 2u << 20, 4608u << 10, 10u << 20, 17700u << 10};
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaStream_t st; cudaStreamCreate(&st);
    for (size_t sz : sizes) {
        size_t n4 = sz / 16; size_t slot = std::max<size_t>(sz, 1u << 20); int nslots = (int)(TOT / slot);
        int blocks = (int)std::max<size_t>(1, std::min<size_t>((n4 + 255) / 256, (size_t)sms * 8));
        cudaGraph_t g; cudaGraphExec_t ge;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        for (int s = 0; s < NST; ++s) rd<<<blocks, 256, 0, st>>>((const float4*)(buf + (size_t)(s % nslots) * slot), n4, out);
        cudaStreamEndCapture(st, &g); cudaGraphInstantiate(&ge, g, 0);
        cudaGraphLaunch(ge, st); cudaStreamSynchronize(st);
        cudaEventRecord(a, st);
        for (int r = 0; r < REPS; ++r) cudaGraphLaunch(ge, st);
        cudaEventRecord(b, st); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b);
        printf("%7.2f MB  graph: %6.2f us/stage |", sz / 1048576.0, ms * 1000 / (REPS * NST));
        for (int mult : {1, 2, 4, 6}) {
            int G = sms * mult;
            cudaMemsetAsync(cnt, 0, sizeof(unsigned) * NST * (REPS + 2), st);
            mega<<<G, 256, 0, st>>>((const float4*)buf, n4, slot / 16, nslots, NST, cnt, out);
            cudaStreamSynchronize(st);
            cudaMemsetAsync(cnt, 0, sizeof(unsigned) * NST * (REPS + 2), st);
            cudaStreamSynchronize(st);
            cudaEventRecord(a, st);
            for (int r = 0; r < REPS; ++r) mega<<<G, 256, 0, st>>>((const float4*)buf, n4, slot / 16, nslots, NST, cnt + (r + 1) * NST, out);
            cudaEventRecord(b, st); cudaEventSynchronize(b);
            cudaEventElapsedTime(&ms, a, b);
            printf(" mega x%d: %6.2f", mult, ms * 1000 / (REPS * NST));
        }
        printf("\n"); fflush(stdout);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }
    return 0;
}
