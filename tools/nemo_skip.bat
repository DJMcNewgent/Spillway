@echo off
rem what each kernel group costs inside the token graph: one run per group left out. Log: logs\nemo_skip.log
cd /d %~dp0..
set CUDA_DEVICE_ORDER=PCI_BUS_ID
del logs\nemo_skip.log 2>nul
for %%m in (0 1 2 4 8 16 32 64 128 256 512 1023) do (
  set NEMO_SKIP=%%m
  echo skip %%m >> logs\nemo_skip.log
  engine\nemo_engine.exe cache\nemo_manifest.txt --ids 1784,8961,1307,5498,1395 --gen 152 --device 1 | findstr decode >> logs\nemo_skip.log
)
echo finished >> logs\nemo_skip.log
