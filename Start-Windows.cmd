@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto setup
where python >nul 2>nul
if errorlevel 1 goto launcher
python -m venv .venv
if errorlevel 1 goto launcher
goto setup
:launcher
py -3 -m venv .venv
if errorlevel 1 goto fail
:setup
if exist ".venv\medvision-plus.ready" goto launch
echo Installing MedVision in its own environment. The first run needs internet.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -c "import run,model"
if errorlevel 1 goto fail
echo ready > ".venv\medvision-plus.ready"
:launch
".venv\Scripts\python.exe" run.py
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check the error above. Use 64-bit Python 3.10 to 3.12 and a working internet connection.
pause
exit /b 1
