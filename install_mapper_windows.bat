@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo [*] Установка OliBomby/Mapperatorinator (локальные .osu 4K карты на GPU/CPU)...
where git >nul 2>&1
if errorlevel 1 (
    echo [ERR] git не найден! Установи Git: winget install Git.Git
    pause
    exit /b 1
)

if not exist "vendor\Mapperatorinator\inference.py" (
    if not exist "vendor" mkdir vendor
    git clone --depth 1 https://github.com/OliBomby/Mapperatorinator.git vendor\Mapperatorinator || (pause & exit /b 1)
)

set MPY=
py -3.11 --version >nul 2>&1 && set MPY=py -3.11
if not defined MPY py -3.12 --version >nul 2>&1 && set MPY=py -3.12
if not defined MPY python --version >nul 2>&1 && set MPY=python
if not defined MPY (
    echo [ERR] Python 3.11/3.12 не найден.
    pause
    exit /b 1
)

if not exist ".venv_mapper\Scripts\python.exe" (
    %MPY% -m venv .venv_mapper || (pause & exit /b 1)
)
set VMPY=".venv_mapper\Scripts\python.exe"
%VMPY% -m pip install --upgrade pip

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [*] NVIDIA не найдена — ставим CPU PyTorch...
    %VMPY% -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
) else (
    echo [*] Найдена NVIDIA GPU — ставим CUDA 12.4 PyTorch!
    %VMPY% -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
)

%VMPY% -m pip install -r vendor\Mapperatorinator\requirements.txt wandb
echo [OK] Mapperatorinator готов! В приложении нажми "★ Прокачать AI" для генерации .osu 4K.
pause
