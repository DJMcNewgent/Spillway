@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Nemotron head to head pieces. usage: nemo_h2h.bat ids | llama | native [8|16]   Logs: logs\nemo_h2h_<part>.log
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set M=%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
if "%1"=="ids" py -3.13 -u tools\nemo_bench_ids.py "%M%" > logs\nemo_h2h_ids.log 2>&1
if "%1"=="llama" py -3.13 -u tools\g4_llama_requests.py profiles\7b9b6c2070be0ab4.json > logs\nemo_h2h_llama.log 2>&1
if "%1"=="native" (
set NEMO_XBITS=%2
py -3.13 -u tools\nemo_native_requests.py "%M%" 1 > logs\nemo_h2h_native%2.log 2>&1
)
echo finished >> logs\nemo_h2h_%1%2.log
