#!/usr/bin/env bash
# Установка OliBomby/Mapperatorinator в изолированное окружение .venv_mapper (Python 3.10/3.11)
# Не трогает основное .venv (Python 3.14)!
# ВНИМАНИЕ: на CPU без NVIDIA CUDA один 3-минутный трек считается несколько минут.
# Для быстрого батч-прогона плейлиста используйте generate_osu_colab.ipynb в Google Colab (бесплатный T4 GPU).
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${BASE_DIR}/vendor/Mapperatorinator"
VENV_DIR="${BASE_DIR}/.venv_mapper"

# Ищем Python 3.10 или 3.11 (или uv)
PY_BIN=""
for cand in python3.10 python3.11; do
    if command -v "$cand" >/dev/null 2>&1; then
        PY_BIN="$(command -v "$cand")"
        break
    fi
done

mkdir -p "${BASE_DIR}/vendor"
if [ ! -d "${REPO_DIR}" ]; then
    git clone --depth 1 https://github.com/OliBomby/Mapperatorinator.git "${REPO_DIR}"
fi

if [ -n "${PY_BIN}" ]; then
    "${PY_BIN}" -m venv "${VENV_DIR}"
elif command -v uv >/dev/null 2>&1; then
    uv venv --python 3.11 "${VENV_DIR}"
else
    echo "Ошибка: нужен python3.10, python3.11 или uv (в системе найден только $(python3 --version))."
    echo "Самый простой способ на Linux: curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "Затем перезапустите этот скрипт."
    exit 1
fi

"${VENV_DIR}/bin/pip" install --upgrade pip
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "Обнаружена NVIDIA GPU — ставим PyTorch с CUDA."
    "${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/requirements.txt"
else
    echo "NVIDIA GPU не найдена — ставим CPU-версию PyTorch (генерация будет медленной)."
    "${VENV_DIR}/bin/pip" install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    "${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/requirements.txt"
fi

echo ""
echo "Готово! Теперь кнопка '★ Прокачать AI' в Rap Karaoke автоматически подхватит .venv_mapper"
echo "и будет сохранять карты osu!mania 4K прямо в ~/.cache/rap_karaoke/<hash>_osu_normal.osu."
