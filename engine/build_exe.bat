@echo off
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set ARCH=-gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89
del bexe.done 2>nul
nvcc -O3 %ARCH% -DSPW_MAIN -o spillway_engine.exe spillway_engine.cu > bexe.log 2>&1
echo exe exit %errorlevel% >> bexe.log
echo done > bexe.done
