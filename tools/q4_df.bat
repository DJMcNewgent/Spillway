@echo off
rem real prompt, 200 greedy tokens, both GPUs: once without and once with the DFlash2 drafter -> logs\q4df.log, logs\q4df.done
rem usage: tools\q4_df.bat [p_min]      (needs logs\q4g_ids.txt from tools\q4_gen.bat)
cd /d %~dp0\..
del logs\q4df.done 2>nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
if not "%1"=="" set SPW_Q4_PMIN=%1
set OPTS=cache\q4_manifest.txt --ids file:logs\q4g_ids.txt --gen 200 --pin --hot --devices 1,0 --split 24 --slots 6400,5000
if "%2"=="" engine\q4_engine.exe %OPTS% > logs\q4df.log 2>&1
engine\q4_engine.exe %OPTS% --dflash cache\q4_dflash_manifest.txt >> logs\q4df.log 2>&1
echo done > logs\q4df.done
