@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Nemotron through the server: reasoning, tool calls, JSON schema. Log: logs\nemo_tools.log
cd /d %~dp0..
py -3.13 -u tests\nemo_tools_check.py "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" > logs\nemo_tools.log 2>&1
echo finished >> logs\nemo_tools.log
