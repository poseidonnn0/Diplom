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
".venv\Scripts\python.exe" -m occupancy.replay %*
if errorlevel 1 (
  echo Check the dataset and the README.
  pause
  exit /b 1
)
pause
