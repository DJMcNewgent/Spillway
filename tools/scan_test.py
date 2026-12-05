"""Builds and runs a standalone comparison of the two delta-net scan kernels (original vs one row per warp) on random
inputs: max difference of the outputs and of the final state for several run lengths. Output: logs\scan_test.log"""
import pathlib
import subprocess

root = pathlib.Path(__file__).resolve().parent.parent
t = (root / "engine" / "prefill.inc").read_text(encoding="utf-8")
a = t.index("// 128 blocks: value head h = block/4")
b = t.index("// per (token, value head): RMS norm")
src = r'''
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
using std::min;
''' + t[a:b] + r'''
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
'''
(root / "tools" / "scan_test.cu").write_text(src, encoding="utf-8")
bat = r'''@echo off
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=1
nvcc -O3 -gencode arch=compute_89,code=sm_89 -o scan_test.exe scan_test.cu > ..\logs\scan_test.log 2>&1
scan_test.exe >> ..\logs\scan_test.log 2>&1
echo done > ..\logs\scan_test.done
'''
(root / "tools" / "scan_test.bat").write_text(bat, encoding="utf-8")
print("written")
