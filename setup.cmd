@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto failed
)
set "PY=.venv\Scripts\python.exe"
set "EXTRA="
if /I "%~1"=="full" set "EXTRA=-r requirements-vision.txt"
if exist "..\packages-win310\*.whl" (
  "%PY%" -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,10) and struct.calcsize('P')==8 else 1)"
  if not errorlevel 1 goto offline
)
"%PY%" -m pip install --only-binary=:all: -r requirements-dev.txt %EXTRA%
goto check
:offline
echo Using offline packages for Python 3.10 x64.
"%PY%" -m pip install --no-index --find-links "..\packages-win310" -r requirements-dev.txt %EXTRA%
:check
if errorlevel 1 goto failed
"%PY%" -m pip check
if errorlevel 1 goto failed
echo Ready. Run start-demo.cmd
exit /b 0
:failed
echo Setup failed. Check Python and README.md
pause
exit /b 1
