@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment is missing.
  echo Run: py -3.12 scripts\bootstrap.py
  pause
  exit /b 1
)
if not exist "frontend\dist\index.html" (
  echo Dashboard build is missing.
  echo Run: .venv\Scripts\python.exe scripts\bootstrap.py
  pause
  exit /b 1
)
if not exist "models\yolov8n.pt" (
  echo Detector model is missing.
  echo Run: .venv\Scripts\python.exe scripts\setup_models.py
  pause
  exit /b 1
)
".venv\Scripts\python.exe" scripts\run.py
if errorlevel 1 (
  echo.
  echo CrowdShield stopped with an error.
  pause
  exit /b 1
)
pause
