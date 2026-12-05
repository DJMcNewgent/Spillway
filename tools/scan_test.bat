@echo off
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=1
nvcc -O3 -gencode arch=compute_89,code=sm_89 -o scan_test.exe scan_test.cu > ..\logs\scan_test.log 2>&1
scan_test.exe >> ..\logs\scan_test.log 2>&1
echo done > ..\logs\scan_test.done
