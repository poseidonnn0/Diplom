@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=3"
set "OPENBLAS_NUM_THREADS=1"
set "YOLO_CONFIG_DIR=%CD%\data\yolo"
set "YOLO_OFFLINE=true"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.cmd first. See README.md
  pause
  exit /b 1
)
set "OCC_DATABASE_URL=sqlite:///:memory:"
set "OCC_RECORD_COUNTS=false"
".venv\Scripts\python.exe" -m occupancy serve --port 8002 --open %* --host 127.0.0.1 --source off
if errorlevel 1 (
  echo Check README.md or run setup.cmd.
  pause
  exit /b 1
)
