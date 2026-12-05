@echo off
rem builds and runs tools\nemo_mvbench.cu. Log: logs\nemo_mvbench.log
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc -O3 -gencode arch=compute_89,code=sm_89 -o nemo_mvbench.exe nemo_mvbench.cu > ..\logs\nemo_mvbench.log 2>&1
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
tools\nemo_mvbench.exe cache\nemo_manifest.txt 1 >> logs\nemo_mvbench.log 2>&1
echo finished >> logs\nemo_mvbench.log
