@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set GRADIO_ANALYTICS_ENABLED=False
"%~dp0.venv\Scripts\python.exe" -u "%~dp0ui.py" %*
if errorlevel 1 (
  echo.
  echo The interface could not start. See the message above.
  pause
)
