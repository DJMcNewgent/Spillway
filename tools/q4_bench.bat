@echo off
rem builds and runs the expert kernel microbenchmark -> logs\q4_bench.log (about 4 GiB of GPU memory for a few seconds)
cd /d %~dp0\..
del logs\q4_bench.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o tools\q4_bench.exe tools\q4_bench.cu > logs\q4_bench.log 2>&1
tools\q4_bench.exe %1 >> logs\q4_bench.log 2>&1
echo done > logs\q4_bench.done
