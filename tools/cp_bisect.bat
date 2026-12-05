@echo off
rem check_prefill under a few switches -> logs\cpb.log   (set NOBUILD=1 to skip the DLL build)
cd /d %~dp0\..
del logs\cpb.done 2>nul
if not "%NOBUILD%"=="1" call engine\build.bat
cd /d %~dp0\..
type engine\build.log | findstr /c:"exit" /c:"error" > logs\cpb.log
echo === default >> logs\cpb.log
py -u tests\check_prefill.py 2>&1 | findstr /c:"tokens:" /c:"at step" >> logs\cpb.log
set SPW_OLDSCAN=1
echo === OLDSCAN >> logs\cpb.log
py -u tests\check_prefill.py 2>&1 | findstr /c:"tokens:" /c:"at step" >> logs\cpb.log
set SPW_NOTILES=1
echo === OLDSCAN and NOTILES >> logs\cpb.log
py -u tests\check_prefill.py 2>&1 | findstr /c:"tokens:" /c:"at step" >> logs\cpb.log
echo done > logs\cpb.done
