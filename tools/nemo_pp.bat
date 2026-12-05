@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem chunk prompt path against the pass by pass path. Log: logs\nemo_pp.log
cd /d %~dp0..
py -3.13 -u tests\nemo_ppath_check.py "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" %* > logs\nemo_pp.log 2>&1
echo finished >> logs\nemo_pp.log
