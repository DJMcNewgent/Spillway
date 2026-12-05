@echo off
rem Builds the dense engine and prints the per tensor kind profile, then the graph speed. Log: logs\q5_prof.log
cd /d %~dp0..
del logs\q5_prof.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
(
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o engine\q5_engine.exe engine\q5_engine.cu
echo build exit %errorlevel%
engine\q5_engine.exe cache\q5_manifest.txt --ids 760,6511,314,9338,369 --prof 5 --bench 60 --device 1
) > logs\q5_prof.log 2>&1
echo done > logs\q5_prof.done
