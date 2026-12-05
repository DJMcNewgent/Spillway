@echo off
rem nsys trace of a real generation (120 tokens, two GPUs) -> logs\q4prof2_cuda_gpu_trace.csv ; then: py tools\q4_prof.py <csv> 24 <token index>
cd /d %~dp0\..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe"
del logs\q4prof2.done 2>nul
del logs\q4prof2_cuda_gpu_trace.csv 2>nul
%NSYS% profile -o logs\q4prof2 --force-overwrite true -t cuda --cuda-graph-trace=node engine\q4_engine.exe cache\q4_manifest.txt --ids file:logs\q4g_ids.txt --gen 60 %* > logs\q4prof2.log 2>&1
%NSYS% stats --force-export=true --report cuda_gpu_trace --format csv -o logs\q4prof2 logs\q4prof2.nsys-rep >> logs\q4prof2.log 2>&1
echo done > logs\q4prof2.done
