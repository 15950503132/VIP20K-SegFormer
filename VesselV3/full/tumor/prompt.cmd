@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\miniconda3\envs\nnunet\python.exe"
set "PYTHONPATH=%CD%\pkgs;%CD%\win\win32;%CD%\win\win32\lib;%CD%\sam2-main;%CD%\..\..\..\ATLAS-120K\deps"
set "PATH=%PYTHONPATH%;%USERPROFILE%\miniconda3\envs\nnunet\Library\bin;%PATH%"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 -u prompt.py %*
if errorlevel 1 pause
