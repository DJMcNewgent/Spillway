@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Nemotron prompt and decode speed at depth. Log: logs\nemo_depth.log
cd /d %~dp0..
py -3.13 -u tests\nemo_depth_check.py "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" %* > logs\nemo_depth.log 2>&1
echo finished >> logs\nemo_depth.log
