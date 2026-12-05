@echo off
rem builds engine\g4_engine.exe (test program) and engine\spillway_g4.dll (the library the native runtime loads)
rem log: engine\g4_build.log
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o g4_engine.exe g4_engine.cu -lcublas > g4_build.log 2>&1
echo exe exit %errorlevel% >> g4_build.log
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -shared -DG4_DLL -o spillway_g4.dll g4_engine.cu -lcublas -Xcompiler "/MD" >> g4_build.log 2>&1
echo dll exit %errorlevel% >> g4_build.log
echo done > g4_build.done
