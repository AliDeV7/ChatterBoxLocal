@echo off
setlocal
cd /d "%~dp0"
set "NO_PROXY=127.0.0.1,localhost,::1,%NO_PROXY%"
set "no_proxy=%NO_PROXY%"
if not exist ".venv\Scripts\python.exe" (
  echo Missing local Python environment. Run the manual setup instructions in README.txt.
  pause
  exit /b 1
)
:loop
".venv\Scripts\python.exe" -B -u app.py %1
if "%ERRORLEVEL%"=="42" (
  echo.
  echo Restarting ChatterLocal...
  set "CHATTER_RESTART=1"
  goto loop
)
if errorlevel 1 pause
