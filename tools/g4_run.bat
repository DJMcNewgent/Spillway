@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Builds the Gemma 4 native engine, runs the reference prompt on the RTX 4090 and compares with the numpy reference.
rem Log: logs\g4_run.log   usage: g4_run.bat [extra engine arguments for a second run, for example --bench 60]
cd /d %~dp0..
del logs\g4_run.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set MODEL=%SPILLWAY_MODELS%\lmstudio\lmstudio-community\gemma-4-26B-A4B-it-GGUF\gemma-4-26B-A4B-it-Q4_K_M.gguf
(
py -3.13 tools\g4_manifest.py "%MODEL%" cache\g4_manifest.txt
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o engine\g4_engine.exe engine\g4_engine.cu 2>&1 | findstr /i "error"
echo build done
engine\g4_engine.exe cache\g4_manifest.txt --ids 2,818,5279,529,7001,563 --gen 6 --dump logs\g4_eng_dump.bin --device 1
py -3.13 tools\g4_cmp.py
if not "%~1"=="" engine\g4_engine.exe cache\g4_manifest.txt --ids 2,818,5279,529,7001,563 --device 1 %*
) > logs\g4_run.log 2>&1
echo done > logs\g4_run.done
