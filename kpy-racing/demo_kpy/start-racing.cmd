@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0local_deps;%~dp0..\..\deps;%PYTHONPATH%"
set "RUNTIME=python"
python -c "import sys;assert sys.version_info[:2]==(3,12)" >nul 2>&1
if errorlevel 1 set "RUNTIME=py -3.12"
%RUNTIME% -c "import torch,numpy,pandas,pywt,scipy" >nul 2>&1
if errorlevel 1 (
 echo Python 3.12 or dependencies missing. See README.txt
 pause
 exit /b 1
)
%RUNTIME% server.py --port 18767 %*
if errorlevel 1 pause
