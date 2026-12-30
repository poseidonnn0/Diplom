@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
if exist ".venv\Scripts\python.exe" goto install
python -c "import sys,struct; sys.exit(0 if sys.version_info[:2]>=(3,10) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 goto nopython
python -m venv .venv
if errorlevel 1 goto failed
:install
set "PY=.venv\Scripts\python.exe"
set "EXTRA="
if /I "%~1"=="full" set "EXTRA=-r requirements-vision.txt"
set "CACHE=..\packages-offline"
if exist "%CACHE%\*.whl" goto offline
if exist "..\packages-win310\*.whl" (
  "%PY%" -c "import sys,struct; sys.exit(0 if sys.version_info[:2]==(3,10) and struct.calcsize('P')==8 else 1)"
  if not errorlevel 1 goto local310
)
if /I "%~2"=="offline" goto missing
if /I "%~1"=="offline" goto missing
"%PY%" -m pip install --no-cache-dir --only-binary=:all: -r requirements-dev.txt %EXTRA%
if errorlevel 1 goto failed
goto check
:local310
set "CACHE=..\packages-win310"
:offline
echo Installing from %CACHE% without network access.
"%PY%" -m pip install --no-index --find-links "%CACHE%" --only-binary=:all: -r requirements-dev.txt %EXTRA%
if errorlevel 1 goto failed
:check
"%PY%" -m pip check
if errorlevel 1 goto failed
echo Ready. Run start-demo.cmd
exit /b 0
:nopython
echo Python x64 3.10 or newer is required. For a new installation use Python 3.12 x64.
goto failed
:missing
echo Offline packages not found. See README.md
:failed
echo Setup failed. Check Python and README.md
pause
exit /b 1
