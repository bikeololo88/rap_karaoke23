#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "========================================================"
echo "  RAP KARAOKE x STREETS OF RAGE x HAUTE42  (LINUX)"
echo "========================================================"
echo "Выбери видеокарту:"
echo "  [1] NVIDIA GeForce / RTX  (CUDA 12.4 — FULL AI суперпрокачка!)"
echo "  [2] AMD Radeon            (ROCm 6.2 — FULL AI на Linux!)"
echo "  [3] CPU / Intel iGPU      (лёгкий режим, быстрый старт)"
read -r -p "Введи 1, 2 или 3 [по умолчанию 1]: " GPU_CHOICE
GPU_CHOICE="${GPU_CHOICE:-1}"

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
VPY=".venv/bin/python"
"$VPY" -m pip install --upgrade pip setuptools wheel

if [ "$GPU_CHOICE" = "1" ]; then
    "$VPY" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    "$VPY" -m pip install -r requirements.txt
    "$VPY" -m pip install onnxruntime-gpu "audio-separator[gpu]"
    STEM_MODE="studio"
    WHISPER_MODEL="medium"
elif [ "$GPU_CHOICE" = "2" ]; then
    "$VPY" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.2
    "$VPY" -m pip install -r requirements.txt
    "$VPY" -m pip install onnxruntime audio-separator
    STEM_MODE="studio"
    WHISPER_MODEL="medium"
else
    "$VPY" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    "$VPY" -m pip install -r requirements.txt
    "$VPY" -m pip install onnxruntime audio-separator
    STEM_MODE="fast"
    WHISPER_MODEL="tiny"
fi

CACHE_DIR="$HOME/.cache/rap_karaoke"
mkdir -p "$CACHE_DIR"
if [ -d "bundled_osu" ]; then
    cp -n bundled_osu/*.osu "$CACHE_DIR/" 2>/dev/null || true
    echo "[OK] Готовые .osu карты скопированы в $CACHE_DIR"
fi

if [ ! -f "$CACHE_DIR/settings.json" ]; then
    "$VPY" - <<PY
import json
from pathlib import Path
p = Path("$CACHE_DIR") / "settings.json"
p.write_text(json.dumps({
    "model": "$WHISPER_MODEL",
    "lang": "ru",
    "words_per_line": 6,
    "player1_name": "МС Игрок 1",
    "player2_name": "Битмейкер",
    "beat_difficulty": "normal",
    "beat_density": 1.0,
    "duo_mode": True,
    "stem_mode": "$STEM_MODE",
    "highway_mode": "gh4",
    "auto_select_lyrics": True,
}, ensure_ascii=False, indent=2), encoding="utf-8")
PY
    echo "[OK] Настройки сохранены (stem_mode=$STEM_MODE, model=$WHISPER_MODEL)."
fi

chmod +x run_newyear.sh setup_mapperatorinator.sh 2>/dev/null || true
echo "[OK] Готово! Запуск: ./run_newyear.sh  (или ./run_newyear.sh --fast)"
