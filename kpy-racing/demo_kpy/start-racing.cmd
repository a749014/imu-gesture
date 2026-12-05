@echo off
cd /d "%~dp0"
set "PYTHONPATH=%~dp0local_deps;%PYTHONPATH%"
py -3.12 server.py --port 18767
pause
