@echo off
rem Nemotron engine: build, plain decode speed, passes with right drafts, check against the reference dump.
rem Log: logs\nemo_eng.log (ends with the word finished). Arguments are passed on to the engine.
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
call engine\nemo_build.bat
cd /d %~dp0..
type engine\nemo_build.log | findstr /i "error exit" > logs\nemo_eng.log
engine\nemo_engine.exe cache\nemo_manifest.txt --ids 1784,8961,1307,5498,1395 --gen 202 --dump logs\nemo_eng_dump.bin --oracle 1,3,7 --device 1 %* >> logs\nemo_eng.log 2>&1
py -3.13 tools\nemo_cmp.py logs\nemo_ref_dump.bin logs\nemo_eng_dump.bin >> logs\nemo_eng.log 2>&1
echo finished >> logs\nemo_eng.log
