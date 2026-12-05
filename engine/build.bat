@echo off
rem Builds the Spillway native engine: spillway_engine.dll (used by the Python front end) and spillway_engine.exe (test and bench tool).
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set ARCH=-gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89
nvcc -O3 %ARCH% -shared -o spillway_engine.dll spillway_engine.cu -Xcompiler "/MD" > build.log 2>&1
echo dll exit %errorlevel% >> build.log
nvcc -O3 %ARCH% -DSPW_MAIN -o spillway_engine.exe spillway_engine.cu >> build.log 2>&1
echo exe exit %errorlevel% >> build.log
echo done > build.done
