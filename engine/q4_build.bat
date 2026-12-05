@echo off
rem builds engine\q4_engine.exe (qwen4exp engine, step 1) -> q4_build.log
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if not exist q4\ggml-common.h copy ..\dev\llama.cpp-src\ggml\src\ggml-common.h q4\ >nul
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o q4_engine.exe q4_engine.cu > q4_build.log 2>&1
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -shared -DQ4_DLL -o spillway_q4.dll q4_engine.cu -Xcompiler "/MD" >> q4_build.log 2>&1
echo exit %errorlevel% >> q4_build.log
