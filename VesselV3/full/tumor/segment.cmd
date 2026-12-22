@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\envs\nnunet\python.exe"
set "PYTHONPATH=%CD%\..\..\..\ATLAS-120K\deps"
set "PATH=%PYTHONPATH%;%USERPROFILE%\miniconda3\envs\nnunet\Library\bin;%PATH%"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 -u predict.py %*
if errorlevel 1 pause
