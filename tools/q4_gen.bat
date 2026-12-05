@echo off
if not defined SPILLWAY_MODELS set SPILLWAY_MODELS=C:\AI\MODELS
rem long generation test of the qwen4exp engine on a real prompt -> logs\q4g.log, logs\q4g.done
rem usage: tools\q4_gen.bat [engine options, e.g. --pin --devices 1,0 --split 24 --slots 7000,5800]
cd /d %~dp0\..
del logs\q4g.done 2>nul
set CUDA_DEVICE_ORDER=PCI_BUS_ID
py -c "import glob,sys; sys.path.insert(0,'.'); from spillway.native import gguf_meta; from spillway.native.tokenizer import Tokenizer; t=Tokenizer(gguf_meta.read(sorted(glob.glob(r'%SPILLWAY_MODELS%\lmstudio\sirfyyn\Qwen3.8-Flash-Next-FLE-GGUF\IQ3_M\*.gguf'))[0], tensors=False)); print(','.join(str(i) for i in t.encode('Write a detailed guide to planning a week long hiking trip in the mountains. Cover gear, food, water, safety, navigation, and what to do when the weather turns.\n\n')))" > logs\q4g_ids.txt
engine\q4_engine.exe cache\q4_manifest.txt --ids file:logs\q4g_ids.txt --gen 200 %* > logs\q4g.log 2>&1
echo done > logs\q4g.done


