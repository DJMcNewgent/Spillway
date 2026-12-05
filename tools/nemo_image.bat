@echo off
rem Nemotron through the server with image requests (engine swap). Log: logs\nemo_image.log
cd /d %~dp0..
py -3.13 -u tests\g4_image_swap_check.py "C:\AI\MODELS\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" > logs\nemo_image.log 2>&1
echo finished >> logs\nemo_image.log
