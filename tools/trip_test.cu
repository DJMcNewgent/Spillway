// Round trip cost between the two GPUs through pinned host memory (no peer to peer on Windows):
// 4090 kernel -> host -> 3090 Ti kernel -> host -> 4090 kernel. Decides how expensive an off-4090 expert is.
// build: nvcc -O3 -o trip_test.exe trip_test.cu      run: trip_test.exe <dev A> <dev B>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__global__ void k_work(const float* in, float* out, int n, int reps) {   // stand-in for a layer's worth of small kernels
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    for (int r = 0; r < reps; ++r) v = v * 1.0001f + 0.5f;
    out[i] = v;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Dev { int id; cudaStream_t s; float *a, *b; };
static void init(Dev& d, int id, int n) {
    d.id = id; cudaSetDevice(id); cudaStreamCreate(&d.s);
    cudaMalloc(&d.a, n * 4); cudaMalloc(&d.b, n * 4); cudaMemset(d.a, 0, n * 4);
}
int main(int argc, char** argv) {
    int A = argc > 1 ? atoi(argv[1]) : 1, B = argc > 2 ? atoi(argv[2]) : 0;
    const int N = 10240, IT = 3000;
    Dev da, db; init(da, A, N); init(db, B, N);
    float *h1, *h2; cudaSetDevice(A); cudaMallocHost(&h1, N * 4); cudaMallocHost(&h2, N * 4);
    cudaDeviceProp pa, pb; cudaGetDeviceProperties(&pa, A); cudaGetDeviceProperties(&pb, B);
    printf("A = %s, B = %s\n", pa.name, pb.name);
    auto stats = [&](const char* name, std::vector<double>& t) {
        std::sort(t.begin(), t.end());
        printf("%-58s median %7.1f us   p10 %7.1f   p90 %7.1f\n", name, t[t.size() / 2] * 1e6, t[t.size() / 10] * 1e6, t[t.size() * 9 / 10] * 1e6);
    };
    for (int bytes : {2560 * 4, 10240 * 4}) {
        int n = bytes / 4;
        std::vector<double> t0, t1, t2, t3;
        for (int it = 0; it < IT; ++it) {
            // (0) kernel on A + sync only: the floor of any host-visible step
            cudaSetDevice(A);
            double s = now();
            k_work<<<(n + 255) / 256, 256, 0, da.s>>>(da.a, da.b, n, 8);
            cudaStreamSynchronize(da.s);
            t0.push_back(now() - s);
            // (1) A kernel -> host
            s = now();
            k_work<<<(n + 255) / 256, 256, 0, da.s>>>(da.a, da.b, n, 8);
            cudaMemcpyAsync(h1, da.b, bytes, cudaMemcpyDeviceToHost, da.s);
            cudaStreamSynchronize(da.s);
            t1.push_back(now() - s);
            // (2) full round trip: A kernel -> host -> B kernel -> host -> A kernel (+ sync)
            s = now();
            k_work<<<(n + 255) / 256, 256, 0, da.s>>>(da.a, da.b, n, 8);
            cudaMemcpyAsync(h1, da.b, bytes, cudaMemcpyDeviceToHost, da.s);
            cudaStreamSynchronize(da.s);
            cudaSetDevice(B);
            cudaMemcpyAsync(db.a, h1, bytes, cudaMemcpyHostToDevice, db.s);
            k_work<<<(n + 255) / 256, 256, 0, db.s>>>(db.a, db.b, n, 8);
            cudaMemcpyAsync(h2, db.b, bytes, cudaMemcpyDeviceToHost, db.s);
            cudaStreamSynchronize(db.s);
            cudaSetDevice(A);
            cudaMemcpyAsync(da.a, h2, bytes, cudaMemcpyHostToDevice, da.s);
            k_work<<<(n + 255) / 256, 256, 0, da.s>>>(da.a, da.b, n, 8);
            cudaStreamSynchronize(da.s);
            t2.push_back(now() - s);
            // (3) one expert's weights (2.3 MB) host -> A, then a kernel: the cost of an on-demand cache fill
            static float* big = nullptr; static float* dbig = nullptr;
            if (!big) { cudaMallocHost(&big, 2400000); cudaMalloc(&dbig, 2400000); }
            s = now();
            cudaMemcpyAsync(dbig, big, 2400000, cudaMemcpyHostToDevice, da.s);
            k_work<<<(n + 255) / 256, 256, 0, da.s>>>(da.a, da.b, n, 8);
            cudaStreamSynchronize(da.s);
            t3.push_back(now() - s);
        }
        printf("payload %d bytes\n", bytes);
        stats("  kernel on A + sync", t0);
        stats("  kernel on A -> host", t1);
        stats("  round trip A -> host -> B -> host -> A", t2);
        stats("  2.3 MB host -> A + kernel + sync (cache fill)", t3);
    }
    return 0;
}
