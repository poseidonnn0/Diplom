@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=3"
set "OPENBLAS_NUM_THREADS=1"
set "YOLO_CONFIG_DIR=%CD%\data\yolo"
if not exist ".venv\Lib\site-packages\ultralytics\__init__.py" (
  echo Run setup.cmd full first. See README.md
  pause
  exit /b 1
)
if not exist "yolov8n.pt" (
  echo Download yolov8n.pt from Ultralytics first. See README.md
  pause
  exit /b 1
)
set "YOLO_OFFLINE=true"
".venv\Scripts\python.exe" -m occupancy sample --open %*
if errorlevel 1 (
  echo Check README.md
  pause
  exit /b 1
)
