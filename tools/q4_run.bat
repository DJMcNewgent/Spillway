@echo off
rem build the qwen4exp engine, run the standard 5 token prompt + 9 generated tokens, compare with the numpy reference dump
rem -> logs\q4e.log, logs\q4e.done   (needs about 22 GiB free on the RTX 4090 for under a minute)
cd /d %~dp0\..
del logs\q4e.done 2>nul
call engine\q4_build.bat
cd /d %~dp0\..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
type engine\q4_build.log | findstr /i "error exit" > logs\q4e.log
engine\q4_engine.exe cache\q4_manifest.txt --ids 760,6511,314,9338,369 --gen 9 --dump logs\q4_eng_dump.bin %* >> logs\q4e.log 2>&1
py tools\q4_cmp.py logs\q4_eng_dump.bin logs\q4_ref_dump.npz >> logs\q4e.log 2>&1
echo done > logs\q4e.done
