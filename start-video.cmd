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
".venv\Scripts\python.exe" -m occupancy sample --open %*
if errorlevel 1 (
  echo Check README.md or run setup.cmd.
  pause
  exit /b 1
)
