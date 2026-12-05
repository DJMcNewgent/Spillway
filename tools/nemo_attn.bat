@echo off
cd /d %~dp0..
py -3.13 -u tests\nemo_attn_check.py "C:\AI\MODELS\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" > logs\nemo_attn.log 2>&1
echo finished >> logs\nemo_attn.log
