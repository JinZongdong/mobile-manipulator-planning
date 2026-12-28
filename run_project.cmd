@echo off
setlocal
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PROJECT_PYTHON=%~dp0environment\runtime\venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" set "PROJECT_PYTHON=%~dp0output\research\ub4_r3\clean_environment\venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" set "PROJECT_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PROJECT_PYTHON%" (
  where python >nul 2>&1 && set "PROJECT_PYTHON=python"
)
if not exist "%PROJECT_PYTHON%" if /I not "%PROJECT_PYTHON%"=="python" (
  echo [project] Python environment not found. Create .venv and pip install -r requirements.txt 1>&2
  exit /b 1
)
"%PROJECT_PYTHON%" -B "%~dp0project.py" %*
exit /b %errorlevel%
