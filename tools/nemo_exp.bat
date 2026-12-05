@echo off
rem Nemotron engine experiments: builds engine\nemo_exp.exe with the switches given as arguments (for example
rem -DNEMO_X8 -DNEMO_PTAIL) and prints the profile with 8 bit inputs. Log: logs\nemo_exp.log (ends with finished)
cd /d %~dp0..\engine
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O3 %* -gencode arch=compute_89,code=sm_89 -o nemo_exp.exe nemo_engine.cu > nemo_exp_build.log 2>&1
echo exe exit %errorlevel% [%*] > ..\logs\nemo_exp.log
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set NEMO_PROF=1
set NEMO_XBITS=8
engine\nemo_exp.exe cache\nemo_manifest.txt --ids 1784,8961,1307,5498,1395 --device 1 >> logs\nemo_exp.log 2>&1
echo finished >> logs\nemo_exp.log
