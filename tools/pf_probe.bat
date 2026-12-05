@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem usage: pf_probe.bat "values" [tokens,tokens] [VAR]   builds the exe, then times prefill (best of 6) for each value of VAR
rem        the value "off" leaves VAR unset; set NOBUILD=1 to skip the build
setlocal enabledelayedexpansion
cd /d %~dp0\..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set M="%SPILLWAY_MODELS%\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"
set N=%~2
if "%N%"=="" set N=512
set V=%3
if "%V%"=="" set V=SPW_GDBG
del logs\pfp.done 2>nul
if not "%NOBUILD%"=="1" call engine\build_exe.bat
cd /d %~dp0\..
type engine\bexe.log > logs\pfp.log
for %%d in (%~1) do (
  set %V%=%%d
  if "%%d"=="off" set %V%=
  echo === %V% %%d >> logs\pfp.log
  for %%n in (%N%) do engine\spillway_engine.exe %M% --ctx 8192 --device 1 --prefill %%n 2>&1 | findstr /c:"prefill" >> logs\pfp.log
)
echo done > logs\pfp.done
