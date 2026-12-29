# Rap Karaoke × Streets of Rage × Haute42 (Новогодний Дуэт)

Один умный установщик (в стиле **PsychoLab**): сам определяет видеокарту, даёт выбрать **NVIDIA / AMD Radeon / CPU**, сразу по выбору докачивает нужные ИИ-веса (**UVR**, **Whisper**, **`silero-vad`**, **Mapperatorinator**), копирует все **9** готовых `.osu 4K` карт и создаёт ярлыки на рабочем столе.

## Установка (1 команда)

### Linux
```bash
chmod +x install.sh && ./install.sh
```

### Windows
1. Установи **Python 3.11** (или 3.12) с [python.org](https://www.python.org/downloads/) с галочкой **Add Python to PATH**.
2. Запусти **`install_windows.bat`** — дальше всё интерактивно по шагам.
*(Если нет `ffmpeg`, в консоли Windows выполни: `winget install Gyan.FFmpeg`.)*

*(Проверка плана без скачивания: `python install.py --dry-run`.)*

## Запуск
- **Полная AI-суперпрокачка (по умолчанию на GPU):** `run_windows.bat` / `./run_newyear.sh` / ярлык **Rap Karaoke NY**.
- **Быстрый запуск DSP (~2с):** `run_windows_fast.bat` / `./run_newyear.sh --fast` / кнопка **`» Быстро`** в шапке.

## Управление
- **Стоковый хитбокс Haute42 (GP2040-CE)** работает **без перепрошивки**:
  - Windows — встроенный **XInput** (`X, Y, RB, LB`, Overdrive = `A`).
  - Linux — `/dev/input/js*`.
  - Всё переназначается через кнопку **`Кнопки → Калибровать 4 кнопки`**.
- **Клавиатура:** **`Q / W / E / R`** (или стрелки), **`Shift / Enter`** — Овердрайв ×2, **`Space`** — пауза, **`Esc`** — выход.

## Что уже зашито в архив
- **`bundled_models/UVR-MDX-NET-Inst_HQ_3.onnx` (`64 МБ`)** — AI-разделение вокала и минуса работает сразу после копирования!
- **`bundled_osu/` (`9` готовых `.osu 4K` карт)** — ставятся автоматически в `~/.cache/rap_karaoke/`.
- **`assets/` + `rza_samples/`** — все спрайты Streets of Rage 4 / Tekken и реальные сэмплы RZA.
