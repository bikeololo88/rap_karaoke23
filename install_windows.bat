@echo off
chcp 65001 >nul
cd /d "%~dp0"

set PY_CMD=
py -3.11 --version >nul 2>&1 && set PY_CMD=py -3.11
if not defined PY_CMD py -3.12 --version >nul 2>&1 && set PY_CMD=py -3.12
if not defined PY_CMD py -3.13 --version >nul 2>&1 && set PY_CMD=py -3.13
if not defined PY_CMD python --version >nul 2>&1 && set PY_CMD=python
if not defined PY_CMD (
    echo [ERR] Python 3.11+ не найден! Установи Python 3.11 с https://www.python.org/ ^(галочка Add to PATH^).
    pause
    exit /b 1
)

%PY_CMD% install.py %*
pause
