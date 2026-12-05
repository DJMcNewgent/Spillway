@echo off
rem Cold cache kernel shape comparison on the RTX 4090. Log: logs\dense_cold.log
cd /d %~dp0..
del logs\dense_cold.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
(
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o tools\dense_cold.exe tools\dense_cold.cu
echo build exit %errorlevel%
tools\dense_cold.exe cache\dense_blk_10_ffn_gate_weight.bin 17408 5120 1
) > logs\dense_cold.log 2>&1
echo done > logs\dense_cold.done
