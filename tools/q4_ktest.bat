@echo off
rem dumps test vectors, builds and runs the qwen4exp kernel unit test -> logs\q4kt.log
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set CUDA_VISIBLE_DEVICES=1
del ..\logs\q4kt.done 2>nul
if not exist ..\engine\q4 mkdir ..\engine\q4
if not exist ..\engine\q4\ggml-common.h copy ..\dev\llama.cpp-src\ggml\src\ggml-common.h ..\engine\q4\ >nul
if not exist ..\logs\q4kt\f32.bin py q4_kt_dump.py > ..\logs\q4kt.log 2>&1
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o q4_ktest.exe q4_ktest.cu >> ..\logs\q4kt.log 2>&1
q4_ktest.exe >> ..\logs\q4kt.log 2>&1
echo done > ..\logs\q4kt.done
