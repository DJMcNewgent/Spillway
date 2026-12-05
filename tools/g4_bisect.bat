@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem usage: g4_bisect.bat N   compares reference and llama.cpp on a copy of the model cut to its first N blocks
cd /d %~dp0..
set M=%SPILLWAY_MODELS%\lmstudio\lmstudio-community\gemma-4-26B-A4B-it-GGUF\gemma-4-26B-A4B-it-Q4_K_M.gguf
set T=cache\g4_L%1.gguf
set IDS=2,818,5279,529,7001,563
if not exist %T% py -3.13 tools\g4_truncate.py "%M%" %T% %1 > logs\g4_bisect_%1.log 2>&1
py -3.13 tools\g4_llama_emb.py %T% %IDS% logs\g4_llama_h_L%1.npy >> logs\g4_bisect_%1.log 2>&1
cd tools
py -3.13 -u g4_variants.py ..\%T% %IDS% 0 ..\logs\g4_llama_h_L%1.npy >> ..\logs\g4_bisect_%1.log 2>&1
cd ..
echo done >> logs\g4_bisect_%1.log
