@echo off
rem zero touch audit of every chat model. Progress: logs\audit_all.out, results: logs\audit_all.jsonl, summary: logs\audit_all.log
cd /d %~dp0..
py -3.13 -u tools\audit_all.py %* > logs\audit_all.out 2>&1
