@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem numpy reference of Nemotron's drafter against the tokens that really follow. Log: logs\nemo_dft_ref.log
cd /d %~dp0..
set /p SEQ=<logs\nemo_seq.txt
py -3.13 tools\nemo_dft_ref.py "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf" "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf" logs\nemo_taps.bin --seq %SEQ% %* > logs\nemo_dft_ref.log 2>&1
echo finished >> logs\nemo_dft_ref.log
