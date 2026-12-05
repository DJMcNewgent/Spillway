@echo off
rem builds engine\nemo_engine.exe (Nemotron 3.5 Bolt, test program). Log: engine\nemo_build.log
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o nemo_engine.exe nemo_engine.cu -lcublas > nemo_build.log 2>&1
echo exe exit %errorlevel% >> nemo_build.log
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -shared -DNEMO_DLL -o spillway_nemo.dll nemo_engine.cu -lcublas -Xcompiler "/MD" >> nemo_build.log 2>&1
echo dll exit %errorlevel% >> nemo_build.log
echo done > nemo_build.done
