@echo off
rem check_state with the wide scan and with the original scan -> logs\cs.log
cd /d %~dp0\..
del logs\cs.done 2>nul
echo === default > logs\cs.log
py -u tests\check_state.py 2>&1 | findstr /c:"tokens:" /c:"Error" >> logs\cs.log
set SPW_OLDSCAN=1
echo === OLDSCAN >> logs\cs.log
py -u tests\check_state.py 2>&1 | findstr /c:"tokens:" /c:"Error" >> logs\cs.log
echo done > logs\cs.done
