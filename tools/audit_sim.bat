@echo off
rem usage: audit_sim.bat TAG GPUS VRAM_MB RAM_MB [extra audit args]
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set SPILLWAY_SIM_GPUS=%2
if not "%3"=="0" set SPILLWAY_SIM_VRAM_MB=%3
set SPILLWAY_SIM_RAM_MB=%4
py -3.13 -u tools\audit_all.py --tag %1 %5 %6 %7 %8 > logs\audit_%1.out 2>&1