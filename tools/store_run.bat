@echo off
rem builds the DLL and exe, runs the draft store check -> logs\store.log   (NOBUILD=1 skips the build)
cd /d %~dp0\..
del logs\store.done 2>nul
if not "%NOBUILD%"=="1" call engine\build.bat
cd /d %~dp0\..
type engine\build.log | findstr /c:"exit" /c:"error" > logs\store.log
py -u tests\store_check.py >> logs\store.log 2>&1
echo done > logs\store.done
