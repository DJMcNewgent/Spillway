@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Nemotron library check through the Python binding. Log: logs\nemo_check.log
cd /d %~dp0..
py -3.13 -u tests\nemo_engine_check.py "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" 1 > logs\nemo_check.log 2>&1
echo finished >> logs\nemo_check.log
