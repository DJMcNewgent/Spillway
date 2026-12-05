@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
cd /d %~dp0
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set NSYS="C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64\nsys.exe"
del prof.done 2>nul
%NSYS% profile -o %1 --force-overwrite true -t cuda spillway_engine.exe "%SPILLWAY_MODELS%\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf" --ctx 8192 --device 1 %2 %3 %4 %5 %6 %7 %8 %9 > prof.log 2>&1
%NSYS% stats --force-export=true --report cuda_gpu_trace --format csv -o %1 %1.nsys-rep >> prof.log 2>&1
echo done > prof.done
