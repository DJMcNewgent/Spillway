@echo off
rem Builds and runs the dense Q4_K kernel benchmark on the RTX 4090 (device 1 in PCI bus order). Log: logs\dense_bench.log
cd /d %~dp0..
del logs\dense_bench.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
(
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o tools\dense_bench.exe tools\dense_bench.cu
echo build exit %errorlevel%
tools\dense_bench.exe cache\dense_blk_10_ffn_gate_weight.bin 17408 5120 1
tools\dense_bench.exe cache\dense_blk_10_ffn_down_weight.bin 5120 17408 1
) > logs\dense_bench.log 2>&1
echo done > logs\dense_bench.done
