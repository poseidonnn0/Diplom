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
title Prostor - Office
echo Office experiment. Press Ctrl+C here to stop.
".venv\Scripts\python.exe" -m occupancy office --open %*
if errorlevel 1 (
  echo Check README.md or run setup.cmd.
  pause
  exit /b 1
)
