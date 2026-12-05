@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem Quality check (drafting on against off) for the three main drafter kinds. Log: logs\check_all.log
cd /d %~dp0..
del logs\check_all.done 2>nul
(
echo ===== Nemotron 3.5 Bolt, LiLiCorr
py -3.13 -u -m spillway check "%SPILLWAY_MODELS%\lmstudio\nvidia\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF\NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
echo ===== Qwen3.8 27B, built in draft head
py -3.13 -u -m spillway check "%SPILLWAY_MODELS%\lmstudio\unsloth\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_S.gguf"
echo ===== Gemma 4 31B, DFlash
py -3.13 -u -m spillway check "%SPILLWAY_MODELS%\lmstudio\lmstudio-community\gemma-4-31B-it-GGUF\gemma-4-31B-it-Q4_K_M.gguf"
) > logs\check_all.log 2>&1
echo done > logs\check_all.done
