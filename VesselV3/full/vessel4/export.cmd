@echo off
cd /d "%~dp0"
"%USERPROFILE%\miniconda3\envs\nnunet\python.exe" -X utf8 convert.py "%~1"
pause
