#!/usr/bin/env python3
"""
Rap Karaoke × Streets of Rage × Haute42 — Умный установщик (Windows / Linux).

Как в PsychoLab:
  Linux:   ./install.sh
  Windows: install_windows.bat  (или python install.py)

Флаги:
  --dry-run   Показать план установки без скачивания пакетов и изменения файлов
"""

from __future__ import annotations

import json
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
CACHE_DIR = Path.home() / ".cache" / "rap_karaoke"
MODELS_DIR = CACHE_DIR / "models"
SETTINGS_FILE = CACHE_DIR / "settings.json"
IS_WIN = sys.platform == "win32"


def detect_hardware() -> tuple[str, str]:
    """Возвращает (backend, human_name): 'nvidia' | 'amd' | 'mps' | 'cpu'."""
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if r.returncode == 0 and r.stdout.strip():
                name = r.stdout.strip().splitlines()[0].split(",")[0].strip()
                return "nvidia", f"NVIDIA {name}"
        except Exception:
            pass

    if shutil.which("rocm-smi"):
        try:
            r = subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True, timeout=8)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    if "GPU" in line.upper() or "Radeon" in line:
                        return "amd", f"AMD {line.strip().split(':')[-1].strip()} (ROCm)"
        except Exception:
            pass

    if Path("/sys/class/kfd/kfd/topology/nodes").exists():
        return "amd", "AMD GPU (ROCm)"

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mps", f"Apple Silicon ({platform.processor()})"

    return "cpu", f"CPU ({platform.processor() or 'unknown'}, {multiprocessing.cpu_count()} ядер)"


def venv_python(venv_path: Path = VENV_DIR) -> Path:
    return venv_path / ("Scripts/python.exe" if IS_WIN else "bin/python")


def run_cmd(cmd: list[str], dry_run: bool = False, cwd: Path | None = None, check: bool = True) -> int:
    printable = " ".join(str(x) for x in cmd)
    if dry_run:
        print(f"  [DRY-RUN] {printable}")
        return 0
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=check).returncode


def ask_yn(prompt: str, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    ans = input(f"{prompt} {hint}: ").strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes", "д", "да", "1")


def check_system_tools() -> None:
    print("\nСистемные проверки:")
    print(f"  ffmpeg : {'OK' if shutil.which('ffmpeg') else 'НЕТ (Windows: winget install Gyan.FFmpeg | Fedora: sudo dnf install ffmpeg | Ubuntu: sudo apt install ffmpeg)'}")
    print(f"  git    : {'OK' if shutil.which('git') else 'НЕТ (нужен только для локального Mapperatorinator)'}")


def choose_gpu(auto_backend: str, auto_name: str) -> tuple[str, str]:
    default_num = {"nvidia": "1", "amd": "2", "mps": "3", "cpu": "3"}.get(auto_backend, "1")
    print(f"\nОбнаружено железо: {auto_name}")
    print("Выбери профиль установки:")
    print("  [1] NVIDIA GeForce / RTX  (CUDA 12.4 — полная AI-скорость!)")
    print("  [2] NVIDIA старая GTX 10  (CUDA 11.8)")
    print("  [3] AMD Radeon            (Linux: ROCm 6.2 | Windows: DirectML ONNX)")
    print("  [4] CPU / Intel iGPU      (лёгкий режим без CUDA)")
    pick = input(f"Выбор [по умолчанию {default_num if default_num != '3' else ('3' if auto_backend == 'amd' else '4')}]: ").strip()
    if not pick:
        pick = "1" if auto_backend == "nvidia" else ("3" if auto_backend == "amd" else "4")

    if pick == "1":
        return "nvidia", "cu124"
    if pick == "2":
        return "nvidia", "cu118"
    if pick == "3":
        return "amd", "rocm6.2" if not IS_WIN else "directml"
    return "cpu", "cpu"


def copy_bundled_assets(dry_run: bool = False) -> None:
    if not dry_run:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    b_osu = BASE_DIR / "bundled_osu"
    if b_osu.exists():
        files = sorted(b_osu.glob("*.osu"))
        if files:
            print(f"\n[*] Копируем {len(files)} готовых .osu 4K карт в {CACHE_DIR}...")
            if not dry_run:
                for src in files:
                    shutil.copy2(src, CACHE_DIR / src.name)

    b_mod = BASE_DIR / "bundled_models"
    if b_mod.exists():
        files = sorted(b_mod.glob("*"))
        if files:
            print(f"[*] Копируем предзашитые модели ({len(files)} шт.) в {MODELS_DIR}...")
            if not dry_run:
                for src in files:
                    if src.is_file():
                        shutil.copy2(src, MODELS_DIR / src.name)


def save_default_settings(backend: str, whisper_model: str, dry_run: bool = False) -> None:
    if SETTINGS_FILE.exists():
        print(f"\n[*] Найден существующий {SETTINGS_FILE} — не перезаписываю.")
        return
    stem_mode = "studio" if backend in ("nvidia", "amd") else "fast"
    payload = {
        "model": whisper_model,
        "lang": "ru",
        "words_per_line": 6,
        "player_name": "МС Игрок 1",
        "player1_name": "МС Игрок 1",
        "player2_name": "Битмейкер",
        "beat_difficulty": "normal",
        "beat_density": 1.0,
        "scroll_scale": 1.0,
        "window_scale": 1.0,
        "duo_mode": True,
        "stem_mode": stem_mode,
        "highway_mode": "gh4",
        "audio_offset_ms": 0,
        "soft_spam": False,
        "battle_sabotage": True,
        "auto_select_lyrics": True,
    }
    print(f"[*] Сохраняем дефолтные настройки (stem_mode={stem_mode}, model={whisper_model})...")
    if not dry_run:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def predownload_weights(vpy: Path, whisper_model: str, want_uvr: bool, want_whisper: bool, dry_run: bool = False) -> None:
    if want_uvr:
        uvr_path = MODELS_DIR / "UVR-MDX-NET-Inst_HQ_3.onnx"
        if uvr_path.exists() and uvr_path.stat().st_size > 10_000_000:
            print(f"[OK] UVR модель уже на месте: {uvr_path.name}")
        else:
            print("\n[*] Докачиваем UVR-MDX-NET-Inst_HQ_3.onnx (~64 МБ)...")
            code = (
                "from pathlib import Path; "
                "from audio_separator.separator import Separator; "
                f"s = Separator(output_dir=r'{CACHE_DIR}', model_file_dir=r'{MODELS_DIR}'); "
                "s.load_model(model_filename='UVR-MDX-NET-Inst_HQ_3.onnx'); "
                "print('[OK] UVR готова!')"
            )
            run_cmd([str(vpy), "-c", code], dry_run=dry_run, check=False)

    if want_whisper:
        print(f"\n[*] Докачиваем Whisper ({whisper_model})...")
        code = f"import whisper; whisper.load_model('{whisper_model}', device='cpu'); print('[OK] Whisper {whisper_model} готов!')"
        run_cmd([str(vpy), "-c", code], dry_run=dry_run, check=False)


def install_mapperatorinator(backend: str, flavor: str, dry_run: bool = False) -> None:
    mapper_dir = BASE_DIR / "vendor" / "Mapperatorinator"
    mapper_venv = BASE_DIR / ".venv_mapper"
    mpy = venv_python(mapper_venv)

    if not shutil.which("git"):
        print("[SKIP] git не найден — пропускаем Mapperatorinator (можно доустановить позже).")
        return

    if not (mapper_dir / "inference.py").exists():
        print("\n[*] Клонируем OliBomby/Mapperatorinator...")
        if not dry_run:
            (BASE_DIR / "vendor").mkdir(exist_ok=True)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/OliBomby/Mapperatorinator.git", str(mapper_dir)], dry_run=dry_run)

    if not mpy.exists():
        print("[*] Создаём отдельное окружение .venv_mapper...")
        run_cmd([sys.executable, "-m", "venv", str(mapper_venv)], dry_run=dry_run)

    run_cmd([str(mpy), "-m", "pip", "install", "--upgrade", "pip"], dry_run=dry_run)
    if backend == "nvidia":
        idx = f"https://download.pytorch.org/whl/{flavor}"
    elif backend == "amd" and not IS_WIN:
        idx = "https://download.pytorch.org/whl/rocm6.2"
    else:
        idx = "https://download.pytorch.org/whl/cpu"
    run_cmd([str(mpy), "-m", "pip", "install", "--index-url", idx, "torch", "torchaudio"], dry_run=dry_run)
    run_cmd([str(mpy), "-m", "pip", "install", "-r", str(mapper_dir / "requirements.txt"), "wandb"], dry_run=dry_run)

    print("[*] Предзагружаем веса Mapperatorinator-v32-mini (~431 МБ)...")
    run_cmd(
        [
            str(mpy),
            "-c",
            "from huggingface_hub import snapshot_download; snapshot_download('OliBomby/Mapperatorinator-v32-mini'); print('[OK] v32-mini готова!')",
        ],
        dry_run=dry_run,
        check=False,
    )


def create_shortcuts(dry_run: bool = False) -> None:
    print("\n[*] Создаём ярлыки...")
    if IS_WIN:
        target = BASE_DIR / "run_windows.bat"
        fast_target = BASE_DIR / "run_windows_fast.bat"
        ps = (
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$s1 = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\Rap Karaoke NY.lnk'); "
            f"$s1.TargetPath = '{target}'; $s1.WorkingDirectory = '{BASE_DIR}'; $s1.Save(); "
            f"$s2 = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\Rap Karaoke NY (Fast).lnk'); "
            f"$s2.TargetPath = '{fast_target}'; $s2.WorkingDirectory = '{BASE_DIR}'; $s2.Save()"
        )
        run_cmd(["powershell", "-NoProfile", "-Command", ps], dry_run=dry_run, check=False)
        return

    icon = BASE_DIR / "rap-karaoke-ny.png"
    exec_main = BASE_DIR / "run_newyear.sh"
    desktop_txt = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Rap Karaoke NY\n"
        "Comment=Rap Karaoke x Streets of Rage x Haute42\n"
        f"Exec={exec_main}\n"
        f"Path={BASE_DIR}\n"
        f"Icon={icon}\n"
        "Terminal=false\n"
        "Categories=AudioVideo;Game;\n"
    )
    apps_dir = Path.home() / ".local" / "share" / "applications"
    desk_dir = Path.home() / "Desktop"
    if dry_run:
        print(f"  [DRY-RUN] write {apps_dir / 'rap-karaoke-ny.desktop'}")
        return
    apps_dir.mkdir(parents=True, exist_ok=True)
    df = apps_dir / "rap-karaoke-ny.desktop"
    df.write_text(desktop_txt, encoding="utf-8")
    df.chmod(0o755)
    if desk_dir.exists():
        dd = desk_dir / "rap-karaoke-ny.desktop"
        dd.write_text(desktop_txt, encoding="utf-8")
        dd.chmod(0o755)
    print(f"[OK] Ярлык создан: {df}")


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    print("=" * 60)
    print("  RAP KARAOKE x STREETS OF RAGE x HAUTE42 — УСТАНОВЩИК")
    print("=" * 60)
    if dry_run:
        print("  (РЕЖИМ --dry-run: пакеты и файлы не изменяются)")

    auto_backend, auto_name = detect_hardware()
    check_system_tools()
    backend, flavor = choose_gpu(auto_backend, auto_name)

    if backend in ("nvidia", "amd") and not IS_WIN and sys.version_info >= (3, 12) and backend == "amd":
        print("\n[WARN] ROCm PyTorch обычно стабильнее на Python 3.10/3.11.")

    print("\nВыбери, что докачать сразу при установке:")
    default_w = "medium" if backend in ("nvidia", "amd") else "tiny"
    w_pick = input(f"  Модель Whisper (tiny / small / medium / none) [{default_w}]: ").strip().lower()
    if not w_pick:
        w_pick = default_w
    want_whisper = w_pick in ("tiny", "small", "medium", "base")
    whisper_model = w_pick if want_whisper else default_w

    want_uvr = ask_yn("  Предзагрузить UVR AI (минус/вокал, ~64 МБ)?", default=(backend in ("nvidia", "amd")))
    want_silero = ask_yn("  Поставить silero-vad (точный микрофон Игрока 1)?", default=True)
    want_mapper = ask_yn(
        "  Поставить локальный Mapperatorinator (.osu 4K на GPU/CPU, ~2 ГБ)?",
        default=(backend == "nvidia"),
    )
    want_shortcut = ask_yn("  Создать ярлык на рабочем столе?", default=True)

    print("\nПлан установки:")
    print(f"  Профиль : {backend.upper()} ({flavor})")
    print(f"  Whisper : {w_pick if want_whisper else 'пропустить'}")
    print(f"  UVR AI  : {'да' if want_uvr else 'нет'}")
    print(f"  Silero  : {'да' if want_silero else 'нет'}")
    print(f"  Mapper  : {'да' if want_mapper else 'нет'}")
    print(f"  Ярлык   : {'да' if want_shortcut else 'нет'}")

    if not dry_run and not ask_yn("\nПогнали устанавливать?", default=True):
        print("Отменено.")
        return

    # 1. Создаём основное .venv
    vpy = venv_python(VENV_DIR)
    if not vpy.exists():
        print("\n[*] Создаём виртуальное окружение .venv...")
        run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)], dry_run=dry_run)

    run_cmd([str(vpy), "-m", "pip", "install", "--timeout", "90", "--upgrade", "pip", "setuptools<81", "wheel"], dry_run=dry_run)

    # 2. Torch под выбранную видеокарту (с увеличенным таймаутом и фолбэком на PyPI)
    print(f"\n[*] Ставим PyTorch ({flavor})...")
    if backend == "nvidia":
        rc = run_cmd([str(vpy), "-m", "pip", "install", "--timeout", "90", "--retries", "3", "--index-url", f"https://download.pytorch.org/whl/{flavor}", "torch", "torchaudio"], dry_run=dry_run, check=False)
        if rc != 0:
            run_cmd([str(vpy), "-m", "pip", "install", "--timeout", "120", "torch", "torchaudio"], dry_run=dry_run)
    elif backend == "amd" and not IS_WIN:
        rc = run_cmd([str(vpy), "-m", "pip", "install", "--timeout", "90", "--retries", "3", "--index-url", "https://download.pytorch.org/whl/rocm6.2", "torch", "torchaudio"], dry_run=dry_run, check=False)
        if rc != 0:
            run_cmd([str(vpy), "-m", "pip", "install", "--timeout", "120", "torch", "torchaudio"], dry_run=dry_run)
    else:
        run_cmd([str(vpy), "-m", "pip", "install", "--timeout", "120", "--retries", "3", "torch", "torchaudio"], dry_run=dry_run)

    # 3. Основные зависимости
    print("\n[*] Ставим зависимости проекта...")
    run_cmd([str(vpy), "-m", "pip", "install", "-r", str(BASE_DIR / "requirements.txt")], dry_run=dry_run)

    # 4. ONNX Runtime + audio-separator под GPU/CPU
    if backend == "nvidia":
        run_cmd([str(vpy), "-m", "pip", "install", "onnxruntime-gpu", "audio-separator[gpu]"], dry_run=dry_run)
    elif backend == "amd" and IS_WIN:
        run_cmd([str(vpy), "-m", "pip", "install", "onnxruntime-directml", "audio-separator"], dry_run=dry_run)
    else:
        run_cmd([str(vpy), "-m", "pip", "install", "onnxruntime", "audio-separator"], dry_run=dry_run)

    if want_silero:
        run_cmd([str(vpy), "-m", "pip", "install", "silero-vad"], dry_run=dry_run, check=False)

    # 5. Копируем готовые 9 .osu и предзашитые модели
    copy_bundled_assets(dry_run=dry_run)

    # 6. Предзагружаем веса UVR / Whisper
    predownload_weights(vpy, whisper_model, want_uvr, want_whisper, dry_run=dry_run)

    # 7. Сохраняем дефолтные настройки (AI-суперпрокачка для GPU, быстрый для CPU)
    save_default_settings(backend, whisper_model, dry_run=dry_run)

    # 8. Опциональный локальный Mapperatorinator
    if want_mapper:
        install_mapperatorinator(backend, flavor, dry_run=dry_run)

    # 9. Ярлыки
    if want_shortcut:
        create_shortcuts(dry_run=dry_run)

    print("\n" + "=" * 60)
    print("  ГОТОВО! ВСЁ ЧИКИ-ПУКИ!")
    if IS_WIN:
        print("  - Запуск (AI / суперпрокачка): run_windows.bat")
        print("  - Запуск (быстрый DSP ~2с):    run_windows_fast.bat")
    else:
        print("  - Запуск (AI / суперпрокачка): ./run_newyear.sh")
        print("  - Запуск (быстрый DSP ~2с):    ./run_newyear.sh --fast")
    print("=" * 60)


if __name__ == "__main__":
    main()
