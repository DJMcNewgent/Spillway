@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Burst pass time for several split-K slice sizes. Output: logs\burst_sweep.log
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set M=%SPILLWAY_MODELS%\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf
del logs\burst_sweep.done 2>nul
call engine\build_exe.bat
cd /d %~dp0..
type engine\bexe.log | findstr /c:"exit" /c:"error" > logs\burst_sweep.log
for %%s in (1 2 4 8 16) do (
  echo == SPW_SPLIT_STEPS=%%s >> logs\burst_sweep.log
  set SPW_SPLIT_STEPS=%%s
  engine\spillway_engine.exe "%M%" --ctx 8192 --device 1 --n 8 --burst 1 | findstr /c:"burst T= 1:" /c:"burst T= 4:" /c:"burst T= 8:" /c:"burst T=16:" /c:"burst T=32:" /c:"commit" /c:"failed" >> logs\burst_sweep.log
)
echo done > logs\burst_sweep.done
