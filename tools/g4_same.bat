@echo off
rem The native Gemma 4 engine on Spillway's three benchmark prompts (same ids, same token limits, greedy, stop at an
rem end token), plain and with 1 to 3 drafts per cycle, on the RTX 4090. Ids come from tools\g4_bench_ids.py.
rem Ends with how far the native output and llama.cpp's own agree. llama.cpp side: tools\g4_llama_tuned.py.
rem Log: logs\g4_same.log   usage: g4_same.bat [build] [extra engine arguments]
cd /d %~dp0..
del logs\g4_same.done 2>nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set EXTRA=%*
if /i "%1"=="build" (
  call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
  nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o engine\g4_engine.exe engine\g4_engine.cu -lcublas 2>&1 | findstr /i "error" > logs\g4_same_build.log
  set EXTRA=%2 %3 %4 %5 %6
)
set COMMON=--draft cache\g4_mtp_manifest.txt --eos 1,106 --nd 0,1,2,3 --device 1 %EXTRA%
(
echo == chat
engine\g4_engine.exe cache\g4_manifest.txt --idsfile logs\g4_ids_chat.txt --bench 320 --out logs\g4_native_out_chat.txt %COMMON%
echo == code
engine\g4_engine.exe cache\g4_manifest.txt --idsfile logs\g4_ids_code.txt --bench 320 --out logs\g4_native_out_code.txt %COMMON%
echo == edit
engine\g4_engine.exe cache\g4_manifest.txt --idsfile logs\g4_ids_edit.txt --bench 400 --out logs\g4_native_out_edit.txt %COMMON%
echo == agreement with llama.cpp
py -3.13 tools\g4_agree.py
) > logs\g4_same.log 2>&1
echo done > logs\g4_same.done
