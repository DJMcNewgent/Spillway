@echo off
rem py = the Python launcher (default interpreter); falls back to python on PATH
where py >nul 2>nul && (py "%~dp0spillway.py" %*) || (python "%~dp0spillway.py" %*)
