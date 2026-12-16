@echo off
setlocal
chcp 65001 >nul
set "ROOT=%~dp0"
if exist "%ROOT%.venv-rocm\Scripts\python.exe" (
  "%ROOT%.venv-rocm\Scripts\python.exe" "%ROOT%pecstorm.py" %*
) else (
  py "%ROOT%pecstorm.py" %*
)
exit /b %ERRORLEVEL%
