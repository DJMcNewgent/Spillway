@echo off
cd /d %~dp0
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
del ..\logs\trip.done 2>nul
nvcc -O3 -o trip_test.exe trip_test.cu > ..\logs\trip.log 2>&1
trip_test.exe 1 0 >> ..\logs\trip.log 2>&1
echo done > ..\logs\trip.done
