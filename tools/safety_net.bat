@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem the safety net around the native engines. Log: logs\safety_net.log   usage: safety_net.bat [MODEL]
cd /d %~dp0..
set M=%~1
if "%M%"=="" set M=%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
py -3.13 -u tests\safety_net_check.py "%M%" > logs\safety_net.log 2>&1
echo finished >> logs\safety_net.log
