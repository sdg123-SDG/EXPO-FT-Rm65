@echo off
setlocal
python -u "%~dp0scripts\start_insert.py" %*
if errorlevel 1 (
  if not defined CI pause
  exit /b 1
)
