@echo off
setlocal
cd /d "%~dp0"
set "NO_PROXY=127.0.0.1,localhost,::1,%NO_PROXY%"
set "no_proxy=%NO_PROXY%"
if not exist "Start.bat" (
  echo Place this launcher next to Start.bat in ChatterLocal.
  pause
  exit /b 1
)
call Start.bat
