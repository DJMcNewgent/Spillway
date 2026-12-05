@echo off
rem 8 bit against 16 bit inputs, token by token on llama.cpp's own output. Log: logs\nemo_bits.log
cd /d %~dp0..
py -3.13 -u tests\nemo_bits_check.py "C:\AI\MODELS\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" > logs\nemo_bits.log 2>&1
echo finished >> logs\nemo_bits.log
