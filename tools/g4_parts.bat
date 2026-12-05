@echo off
rem Rebuilds the Gemma 4 native engine and times the pieces of a cycle on the chat prompt. Log: logs\g4_parts.log
rem usage: g4_parts.bat [extra engine arguments]
cd /d %~dp0..
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set /p IDS=<logs\g4_chat_ids.txt
(
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o engine\g4_engine.exe engine\g4_engine.cu -lcublas 2>&1 | findstr /i "error"
echo build done
engine\g4_engine.exe cache\g4_manifest.txt --ids %IDS% --draft cache\g4_mtp_manifest.txt --parts --device 1 %*
) > logs\g4_parts.log 2>&1
echo done >> logs\g4_parts.log
