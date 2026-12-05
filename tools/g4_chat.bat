@echo off
rem Times the Gemma 4 native engine on a real chat prompt, plain and with 1 to 3 drafts per cycle, on the RTX 4090.
rem The prompt ids come from logs\g4_chat_ids.txt (one line, comma separated; tools\g4_llama_ref.py --chat prints them).
rem Log: logs\g4_chat_<offset>.log   usage: g4_chat.bat [draft position offset, default 1] [tokens, default 280]
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set OFF=%1
if "%OFF%"=="" set OFF=1
set NTOK=%2
if "%NTOK%"=="" set NTOK=280
set /p IDS=<logs\g4_chat_ids.txt
engine\g4_engine.exe cache\g4_manifest.txt --ids %IDS% --draft cache\g4_mtp_manifest.txt --doff %OFF% --bench %NTOK% --nd 0,1,2,3 --device 1 > logs\g4_chat_%OFF%.log 2>&1
echo done >> logs\g4_chat_%OFF%.log
