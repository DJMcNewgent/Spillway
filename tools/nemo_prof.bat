@echo off
rem Nemotron engine: build, then time per kind of work for passes of 1, 4 and 8 tokens. Log: logs\nemo_prof.log
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set NEMO_PROF=1
call engine\nemo_build.bat
cd /d %~dp0..
type engine\nemo_build.log | findstr /i "error exit" > logs\nemo_prof.log
engine\nemo_engine.exe cache\nemo_manifest.txt --ids 1784,8961,1307,5498,1395 --device 1 %* >> logs\nemo_prof.log 2>&1
echo finished >> logs\nemo_prof.log
