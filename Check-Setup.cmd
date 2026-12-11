@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
"%~dp0.venv\Scripts\python.exe" -u "%~dp0check_setup.py" --load-models
echo.
pause
