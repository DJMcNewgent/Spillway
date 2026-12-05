@echo off
rem nsys kernel trace of the qwen4exp engine (prompt, a few tokens, two warm replays) -> logs\q4prof_cuda_gpu_trace.csv
cd /d %~dp0\..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe"
del logs\q4prof.done 2>nul
del logs\q4prof_cuda_gpu_trace.csv 2>nul
%NSYS% profile -o logs\q4prof --force-overwrite true -t cuda --cuda-graph-trace=node engine\q4_engine.exe cache\q4_manifest.txt --ids 760,6511,314,9338,369 --gen 3 %* > logs\q4prof.log 2>&1
%NSYS% stats --force-export=true --report cuda_gpu_trace --format csv -o logs\q4prof logs\q4prof.nsys-rep >> logs\q4prof.log 2>&1
echo done > logs\q4prof.done



