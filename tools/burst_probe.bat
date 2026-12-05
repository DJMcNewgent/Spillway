@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem builds the exe, then prints decode speed, the burst pass time per T, and prefill at 512 / 2048 tokens -> logs\bp.log
cd /d %~dp0\..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set M="%SPILLWAY_MODELS%\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"
del logs\bp.done 2>nul
if not "%NOBUILD%"=="1" call engine\build_exe.bat
cd /d %~dp0\..
type engine\bexe.log | findstr /c:"exit" /c:"error" > logs\bp.log
engine\spillway_engine.exe %M% --ctx 8192 --device 1 --n 8 --bench 256 --burst 1 2>&1 | findstr /c:"burst T" /c:"decode rep 2" /c:"commit" >> logs\bp.log
for %%n in (512 2048) do engine\spillway_engine.exe %M% --ctx 8192 --device 1 --prefill %%n 2>&1 | findstr /c:"prefill" >> logs\bp.log
echo done > logs\bp.done
