@echo off
rem Rebuilds the Gemma 4 native engine, checks it against both references, then times plain and drafted decoding on
rem the RTX 4090. Log: logs\g4_bench.log   usage: g4_bench.bat [draft position offset, default 1] [tokens, default 300]
cd /d %~dp0..
del logs\g4_bench.done 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set OFF=%1
if "%OFF%"=="" set OFF=1
set NTOK=%2
if "%NTOK%"=="" set NTOK=300
(
nvcc -O3 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o engine\g4_engine.exe engine\g4_engine.cu -lcublas 2>&1 | findstr /i "error"
echo build done
engine\g4_engine.exe cache\g4_manifest.txt --ids 2,818,5279,529,7001,563 --dump logs\g4_eng_dump.bin --gen 4 --draft cache\g4_mtp_manifest.txt --ddump logs\g4_eng_ddump.bin --doff %OFF% --bench %NTOK% --nd 0,1,2,3 --device 1
py -3.13 tools\g4_cmp.py
py -3.13 tools\g4_draft_cmp.py %OFF%
) > logs\g4_bench.log 2>&1
echo done > logs\g4_bench.done
