@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Сначала запусти install_windows.bat!
    pause
    exit /b 1
)
".venv\Scripts\python.exe" rap_karaoke_app.py --fast
if errorlevel 1 pause
