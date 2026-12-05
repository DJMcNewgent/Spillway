@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem a prompt beyond the native context through the server (engine swap). Log: logs\long_swap.log   usage: long_swap.bat [MODEL] [lines]
cd /d %~dp0..
set M=%~1
if "%M%"=="" set M=%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
py -3.13 -u tests\long_swap_check.py "%M%" %2 %3 > logs\long_swap.log 2>&1
echo finished >> logs\long_swap.log
