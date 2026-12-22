@echo off
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\miniconda3\envs\nnunet\Library\bin;%PATH%"
set "PYTHONPATH=%CD%\..\..\ATLAS-120K\deps"
"%USERPROFILE%\miniconda3\envs\nnunet\python.exe" -X utf8 -u train.py
if errorlevel 1 pause
