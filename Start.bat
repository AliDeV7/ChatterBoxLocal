@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing local Python environment. Run the manual setup instructions in README.txt.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -B -u app.py %1
if errorlevel 1 pause
