@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Builds the dense engine, runs the reference prompt on the RTX 4090 and compares with the numpy reference dump.
rem Log: logs\q5_run.log
cd /d %~dp0..
del logs\q5_run.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set MODEL=%SPILLWAY_MODELS%\lmstudio\orcarouter\Qwen3.8-27B-Uncensored-GGUF\Qwen3.8-27B-Uncensored-Q4_K_M.gguf
(
py -3.13 tools\q5_manifest.py "%MODEL%" cache\q5_manifest.txt
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o engine\q5_engine.exe engine\q5_engine.cu
echo build exit %errorlevel%
engine\q5_engine.exe cache\q5_manifest.txt --ids 760,6511,314,9338,369 --gen 6 --dump logs\q5_eng_dump.bin --device 1
py -3.13 tools\q5_cmp.py
engine\q5_engine.exe cache\q5_manifest.txt --ids 760,6511,314,9338,369 --bench 60 --device 1
) > logs\q5_run.log 2>&1
echo done > logs\q5_run.done
