@echo off
rem Does sliding the window caches change the output? The edit prompt (1121 tokens) plus 2600 generated tokens, greedy:
rem once with a window cache that never slides (4096 positions), once with the smallest one (3104, slides on the way),
rem once more with the global caches in half precision. Log: logs\g4_slide.log
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set COMMON=cache\g4_manifest.txt --idsfile logs\g4_ids_edit.txt --draft cache\g4_mtp_manifest.txt --bench 2600 --nd 2 --device 1 --ctx 8192
(
echo == window cache 4096, never slides
engine\g4_engine.exe %COMMON% --wcap 4096 --out logs\g4_slide_a.txt
echo == window cache 3104, slides
engine\g4_engine.exe %COMMON% --wcap 3104 --out logs\g4_slide_b.txt
echo == window cache 3104, global caches in half precision
engine\g4_engine.exe %COMMON% --wcap 3104 --kvhalf 1 --out logs\g4_slide_c.txt
py -3.13 tools\ids_same.py logs\g4_slide_a.txt logs\g4_slide_b.txt "never slides against slides"
py -3.13 tools\ids_same.py logs\g4_slide_a.txt logs\g4_slide_c.txt "single against half precision global caches"
) > logs\g4_slide.log 2>&1
echo done >> logs\g4_slide.log
