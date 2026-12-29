#!/usr/bin/env python3
"""
installer_gui.py — Простой GUI-установщик «в одну кнопку» для Rap Karaoke NY.

- Автоматически определяет видеокарту (NVIDIA / AMD Radeon / CPU) и выбирает профиль.
- На Windows при сборке в Setup_RapKaraokeNY.exe содержит payload.zip внутри (_MEIPASS),
  распаковывает его в %LOCALAPPDATA%\\RapKaraokeNY, при необходимости сам ставит Python 3.11
  и ffmpeg через winget, ставит .venv + CUDA/DirectML/CPU PyTorch + зависимости,
  копирует готовые 9 .osu и UVR-модель, создаёт ярлык и сам запускает игру!
- Флаг --dry-run проверяет логику без скачивания и записи.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

IS_WIN = sys.platform == "win32"
CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0
APP_NAME = "Rap Karaoke NY"


def _resource_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def _default_install_dir() -> Path:
    if getattr(sys, "frozen", False):
        if IS_WIN:
            base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
            return base / "RapKaraokeNY"
        return Path.home() / "RapKaraokeNY"
    return Path(__file__).resolve().parent


def detect_gpu() -> tuple[str, str]:
    """Возвращает (profile, human_label): profile = 'nvidia' | 'amd' | 'cpu'."""
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=6,
                creationflags=CREATE_NO_WINDOW,
            )
            if r.returncode == 0 and r.stdout.strip():
                return "nvidia", f"NVIDIA {r.stdout.strip().splitlines()[0].strip()}"
        except Exception:
            pass

    if IS_WIN:
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                capture_output=True, text=True, timeout=8,
                creationflags=CREATE_NO_WINDOW,
            )
            if r.returncode == 0:
                names = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
                for nm in names:
                    low = nm.lower()
                    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx")):
                        return "nvidia", nm
                for nm in names:
                    low = nm.lower()
                    if any(k in low for k in ("amd", "radeon")):
                        return "amd", nm
                if names:
                    return "cpu", names[0]
        except Exception:
            pass

    if shutil.which("rocm-smi"):
        try:
            r = subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True, timeout=6)
            if r.returncode == 0:
                for line in r.stdout.splitlines():
                    if "GPU" in line.upper() or "Radeon" in line:
                        return "amd", f"AMD {line.strip().split(':')[-1].strip()}"
        except Exception:
            pass

    if Path("/sys/class/kfd/kfd/topology/nodes").exists():
        return "amd", "AMD Radeon (ROCm)"

    return "cpu", f"CPU ({platform.processor() or 'Intel/AMD'}, {multiprocessing.cpu_count()} ядер)"


def _find_system_python() -> list[str] | None:
    if not getattr(sys, "frozen", False):
        return [sys.executable]
    if IS_WIN:
        for cmd in (["py", "-3.11"], ["py", "-3.12"], ["py", "-3.13"], ["python"]):
            try:
                r = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=5, creationflags=CREATE_NO_WINDOW)
                if r.returncode == 0:
                    return cmd
            except Exception:
                continue
        return None
    for cmd in (["python3.11"], ["python3.12"], ["python3"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


class InstallerApp:
    BG = "#0d1226"
    CARD = "#151d3a"
    FG = "#eef3ff"
    MUTED = "#98abd9"
    ACCENT = "#2df08a"
    GOLD = "#ffd93d"

    def __init__(self, root: tk.Tk, dry_run: bool = False) -> None:
        self.root = root
        self.dry_run = dry_run
        self.root.title("Rap Karaoke NY — Установщик")
        self.root.configure(bg=self.BG)
        self.root.geometry("540x430")
        self.root.resizable(False, False)

        self.auto_prof, self.auto_label = detect_gpu()
        self.profile_var = tk.StringVar(value=self.auto_prof)
        self.full_ai_var = tk.BooleanVar(value=(self.auto_prof in ("nvidia", "amd")))
        self.mapper_var = tk.BooleanVar(value=(self.auto_prof == "nvidia"))
        self.log_visible = False
        self._msg_q: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self._busy = False

        self._build_ui()
        self._pump_queue()

    def _build_ui(self) -> None:
        wrap = tk.Frame(self.root, bg=self.BG, padx=24, pady=18)
        wrap.pack(fill="both", expand=True)

        tk.Label(
            wrap, text="★  RAP KARAOKE NY",
            bg=self.BG, fg=self.GOLD, font=("DejaVu Sans", 16, "bold"),
        ).pack(anchor="w")
        tk.Label(
            wrap, text=f"Найдено: {self.auto_label}",
            bg=self.BG, fg=self.ACCENT if self.auto_prof != "cpu" else self.MUTED,
            font=("DejaVu Sans", 10, "bold"),
        ).pack(anchor="w", pady=(2, 14))

        card = tk.Frame(wrap, bg=self.CARD, highlightbackground="#2c3e73", highlightthickness=1, padx=16, pady=12)
        card.pack(fill="x")

        tk.Label(card, text="Видеокарта:", bg=self.CARD, fg=self.FG, font=("DejaVu Sans", 10, "bold")).pack(anchor="w", pady=(0, 6))
        rb_row = tk.Frame(card, bg=self.CARD)
        rb_row.pack(fill="x", pady=(0, 10))
        for val, text in (
            ("nvidia", "NVIDIA (CUDA)"),
            ("amd", "AMD Radeon"),
            ("cpu", "CPU (лёгкий)"),
        ):
            rb = tk.Radiobutton(
                rb_row, text=text, variable=self.profile_var, value=val,
                command=self._on_profile_change,
                bg=self.CARD, fg=self.FG, selectcolor="#0b1022",
                activebackground=self.CARD, activeforeground=self.GOLD,
                font=("DejaVu Sans", 10),
            )
            rb.pack(side="left", padx=(0, 14))

        tk.Checkbutton(
            card, text="Полный AI (UVR + Whisper medium + 9 готовых .osu)",
            variable=self.full_ai_var,
            bg=self.CARD, fg=self.FG, selectcolor="#0b1022",
            activebackground=self.CARD, activeforeground=self.FG,
            font=("DejaVu Sans", 10),
        ).pack(anchor="w", pady=2)

        self.mapper_chk = tk.Checkbutton(
            card, text="Локальный генератор .osu (Mapperatorinator на GPU)",
            variable=self.mapper_var,
            bg=self.CARD, fg=self.FG, selectcolor="#0b1022",
            activebackground=self.CARD, activeforeground=self.FG,
            font=("DejaVu Sans", 10),
        )
        self.mapper_chk.pack(anchor="w", pady=2)

        self.status_lbl = tk.Label(
            wrap, text="Готов к установке — нажми кнопку ниже.",
            bg=self.BG, fg=self.MUTED, font=("DejaVu Sans", 10),
            anchor="w",
        )
        self.status_lbl.pack(fill="x", pady=(16, 4))

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("NY.Horizontal.TProgressbar", troughcolor="#151d3a", background=self.ACCENT, thickness=12)
        self.prog = ttk.Progressbar(wrap, style="NY.Horizontal.TProgressbar", maximum=100, value=0)
        self.prog.pack(fill="x", pady=(0, 14))

        self.install_btn = tk.Button(
            wrap, text="▶  УСТАНОВИТЬ И ЗАПУСТИТЬ",
            command=self._start_install,
            bg=self.ACCENT, fg="#081218",
            activebackground=self.GOLD, activeforeground="#081218",
            relief="flat", bd=0, pady=12,
            font=("DejaVu Sans", 12, "bold"),
            cursor="hand2",
        )
        self.install_btn.pack(fill="x")

        foot = tk.Frame(wrap, bg=self.BG)
        foot.pack(fill="x", pady=(10, 0))
        self.log_btn = tk.Button(
            foot, text="Показать детали ▾", command=self._toggle_log,
            bg=self.BG, fg=self.MUTED, activebackground=self.BG, activeforeground=self.FG,
            relief="flat", bd=0, font=("DejaVu Sans", 9),
        )
        self.log_btn.pack(side="left")

        hint_txt = f"Папка: {_default_install_dir()}"
        tk.Label(foot, text=hint_txt[-44:], bg=self.BG, fg="#62739e", font=("DejaVu Sans", 8)).pack(side="right")

        self.log_box = scrolledtext.ScrolledText(
            wrap, height=7, bg="#080c1c", fg="#b8c8ef",
            font=("DejaVu Sans Mono", 8), relief="flat", bd=0,
        )

    def _on_profile_change(self) -> None:
        p = self.profile_var.get()
        if p == "nvidia":
            self.full_ai_var.set(True)
            self.mapper_var.set(True)
        elif p == "amd":
            self.full_ai_var.set(True)
            self.mapper_var.set(False)
        else:
            self.full_ai_var.set(False)
            self.mapper_var.set(False)

    def _toggle_log(self) -> None:
        self.log_visible = not self.log_visible
        if self.log_visible:
            self.root.geometry("540x570")
            self.log_box.pack(fill="both", expand=True, pady=(8, 0))
            self.log_btn.config(text="Скрыть детали ▴")
        else:
            self.log_box.pack_forget()
            self.root.geometry("540x430")
            self.log_btn.config(text="Показать детали ▾")

    def _log(self, msg: str) -> None:
        self._msg_q.put(("log", msg))

    def _status(self, pct: int, text: str) -> None:
        self._msg_q.put(("status", (pct, text)))

    def _pump_queue(self) -> None:
        while True:
            try:
                kind, payload = self._msg_q.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                pct, text = payload
                self.prog["value"] = pct
                self.status_lbl.config(text=text, fg=self.FG)
            elif kind == "log":
                self.log_box.insert("end", str(payload) + "\n")
                self.log_box.see("end")
            elif kind == "done":
                self._busy = False
                self.install_btn.config(state="normal", text="✓  ГОТОВО — ЗАПУСТИТЬ СНОВА")
                self.status_lbl.config(text="Всё установлено и запущено!", fg=self.ACCENT)
                self.prog["value"] = 100
                if self.dry_run:
                    messagebox.showinfo("Dry-run", "Проверка плана установки прошла успешно!")
            elif kind == "error":
                self._busy = False
                self.install_btn.config(state="normal", text="↻  ПОВТОРИТЬ УСТАНОВКУ")
                self.status_lbl.config(text=f"Ошибка: {str(payload)[:56]}", fg="#ff5c77")
                if not self.log_visible:
                    self._toggle_log()
                messagebox.showerror("Ошибка установки", str(payload))
        self.root.after(80, self._pump_queue)

    def _run_step(self, cmd: list[str], cwd: Path | None = None, check: bool = True) -> int:
        self._log("$ " + " ".join(str(c) for c in cmd))
        if self.dry_run:
            return 0
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                self._log(s)
        rc = proc.wait()
        if check and rc != 0:
            raise RuntimeError(f"Команда завершилась с кодом {rc}: {cmd[0]}")
        return rc

    def _start_install(self) -> None:
        if self._busy:
            return
        self._busy = True
        self.install_btn.config(state="disabled", text="УСТАНАВЛИВАЕМ…")
        prof = self.profile_var.get()
        full_ai = bool(self.full_ai_var.get())
        want_mapper = bool(self.mapper_var.get())
        threading.Thread(
            target=self._worker,
            args=(prof, full_ai, want_mapper),
            daemon=True,
        ).start()

    def _worker(self, prof: str, full_ai: bool, want_mapper: bool) -> None:
        try:
            install_dir = _default_install_dir()
            cache_dir = Path.home() / ".cache" / "rap_karaoke"
            models_dir = cache_dir / "models"

            # 1. Распаковка payload.zip (если запущены из Setup_RapKaraokeNY.exe)
            payload_zip = _resource_root() / "payload.zip"
            if payload_zip.exists():
                self._status(6, "Распаковываем файлы игры, 9 .osu и UVR…")
                self._log(f"Extracting {payload_zip} -> {install_dir}")
                if not self.dry_run:
                    install_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(payload_zip, "r") as zf:
                        zf.extractall(install_dir)
                # Если внутри архива верхняя папка rap_karaoke_ny/ — работаем из неё
                if (install_dir / "rap_karaoke_ny" / "rap_karaoke_app.py").exists():
                    install_dir = install_dir / "rap_karaoke_ny"

            # 2. Проверка Python 3.11+ (на Windows при отсутствии — ставим через winget)
            self._status(12, "Проверяем Python и ffmpeg…")
            sys_py = _find_system_python()
            if sys_py is None:
                if IS_WIN and shutil.which("winget"):
                    self._status(14, "Устанавливаем Python 3.11…")
                    self._run_step(
                        ["winget", "install", "-e", "--id", "Python.Python.3.11", "--source", "winget", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
                        check=False,
                    )
                    # Проверяем типичный путь установки Python 3.11
                    cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe"
                    if cand.exists():
                        sys_py = [str(cand)]
                    else:
                        sys_py = _find_system_python()
                if sys_py is None and not self.dry_run:
                    raise RuntimeError("Не найден Python 3.11+. Установи Python 3.11 с python.org (Add to PATH) и повтори.")
                sys_py = sys_py or ["python"]

            if IS_WIN and not shutil.which("ffmpeg") and shutil.which("winget"):
                self._status(18, "Устанавливаем ffmpeg…")
                self._run_step(
                    ["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--source", "winget", "--accept-source-agreements", "--accept-package-agreements", "--silent"],
                    check=False,
                )

            # 3. Создаём .venv
            venv_dir = install_dir / ".venv"
            vpy = venv_dir / ("Scripts/python.exe" if IS_WIN else "bin/python")
            if not vpy.exists():
                self._status(24, "Создаём окружение .venv…")
                self._run_step(sys_py + ["-m", "venv", str(venv_dir)], cwd=install_dir)
            self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "--upgrade", "pip", "setuptools<81", "wheel"], cwd=install_dir)

            # 4. PyTorch под выбранную видеокарту (с увеличенным таймаутом и фолбэком на PyPI при блокировке/таймауте CDN)
            self._status(36, f"Ставим PyTorch ({prof.upper()})…")
            if prof == "nvidia":
                rc = self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "--retries", "3", "--index-url", "https://download.pytorch.org/whl/cu124", "torch", "torchaudio"], check=False)
                if rc != 0:
                    self._log("[WARN] cu124 недоступен — пробуем cu121…")
                    rc = self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "--retries", "2", "--index-url", "https://download.pytorch.org/whl/cu121", "torch", "torchaudio"], check=False)
                if rc != 0:
                    self._log("[WARN] download.pytorch.org недоступен — ставим torch с PyPI (CPU fallback).")
                    self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "120", "--retries", "3", "torch", "torchaudio"])
            elif prof == "amd" and not IS_WIN:
                rc = self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "--retries", "3", "--index-url", "https://download.pytorch.org/whl/rocm6.2", "torch", "torchaudio"], check=False)
                if rc != 0:
                    self._log("[WARN] ROCm CDN недоступен — ставим torch с PyPI.")
                    self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "120", "--retries", "3", "torch", "torchaudio"])
            else:
                # На Windows/CPU PyPI даёт официальные колёса torch и работает значительно стабильнее CDN PyTorch
                rc = self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "120", "--retries", "3", "torch", "torchaudio"], check=False)
                if rc != 0:
                    self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "120", "--retries", "3", "--index-url", "https://download.pytorch.org/whl/cpu", "torch", "torchaudio"])

            # 5. Зависимости + ONNX/UVR + Silero
            self._status(56, "Ставим зависимости и звуковой движок…")
            self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "-r", str(install_dir / "requirements.txt")])
            if prof == "nvidia":
                rc = self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "onnxruntime-gpu", "audio-separator[gpu]"], check=False)
                if rc != 0:
                    self._log("[WARN] onnxruntime-gpu не встал — ставим CPU onnxruntime + audio-separator.")
                    self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "onnxruntime", "audio-separator"])
            elif prof == "amd" and IS_WIN:
                rc = self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "onnxruntime-directml", "audio-separator"], check=False)
                if rc != 0:
                    self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "onnxruntime", "audio-separator"])
            else:
                self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "onnxruntime", "audio-separator"])
            self._run_step([str(vpy), "-m", "pip", "install", "--timeout", "90", "silero-vad"], check=False)

            # 6. Копируем 9 .osu и UVR-модель
            self._status(68, "Подключаем 9 .osu карт и UVR-модель…")
            if not self.dry_run:
                cache_dir.mkdir(parents=True, exist_ok=True)
                models_dir.mkdir(parents=True, exist_ok=True)
                b_osu = install_dir / "bundled_osu"
                if b_osu.exists():
                    for src in b_osu.glob("*.osu"):
                        shutil.copy2(src, cache_dir / src.name)
                b_mod = install_dir / "bundled_models"
                if b_mod.exists():
                    for src in b_mod.glob("*"):
                        if src.is_file():
                            shutil.copy2(src, models_dir / src.name)

            # 7. Предзагрузка весов UVR (если не зашито) и Whisper
            whisper_model = "medium" if (full_ai and prof in ("nvidia", "amd")) else ("small" if full_ai else "tiny")
            if full_ai:
                uvr_f = models_dir / "UVR-MDX-NET-Inst_HQ_3.onnx"
                if not uvr_f.exists():
                    self._status(73, "Докачиваем UVR AI (~64 МБ)…")
                    self._run_step([
                        str(vpy), "-c",
                        f"from audio_separator.separator import Separator; s=Separator(output_dir=r'{cache_dir}', model_file_dir=r'{models_dir}'); s.load_model('UVR-MDX-NET-Inst_HQ_3.onnx')",
                    ], check=False)
                self._status(78, f"Докачиваем Whisper ({whisper_model})…")
                self._run_step([str(vpy), "-c", f"import whisper; whisper.load_model('{whisper_model}', device='cpu')"], check=False)

            # 8. Настройки по умолчанию (суперпрокачка для GPU)
            sf = cache_dir / "settings.json"
            if not sf.exists() and not self.dry_run:
                stem_mode = "studio" if (full_ai and prof in ("nvidia", "amd")) else "fast"
                sf.write_text(json.dumps({
                    "model": whisper_model, "lang": "ru", "words_per_line": 6,
                    "player1_name": "МС Игрок 1", "player2_name": "Битмейкер",
                    "beat_difficulty": "normal", "beat_density": 1.0,
                    "duo_mode": True, "stem_mode": stem_mode,
                    "highway_mode": "gh4", "auto_select_lyrics": True,
                }, ensure_ascii=False, indent=2), encoding="utf-8")

            # 9. Локальный Mapperatorinator (по галочке)
            if want_mapper and shutil.which("git"):
                self._status(84, "Ставим Mapperatorinator (.osu 4K)…")
                m_dir = install_dir / "vendor" / "Mapperatorinator"
                m_venv = install_dir / ".venv_mapper"
                mpy = m_venv / ("Scripts/python.exe" if IS_WIN else "bin/python")
                if not (m_dir / "inference.py").exists():
                    if not self.dry_run:
                        (install_dir / "vendor").mkdir(exist_ok=True)
                    self._run_step(["git", "clone", "--depth", "1", "https://github.com/OliBomby/Mapperatorinator.git", str(m_dir)], check=False)
                if (m_dir / "inference.py").exists():
                    if not mpy.exists():
                        self._run_step(sys_py + ["-m", "venv", str(m_venv)], check=False)
                    idx = "https://download.pytorch.org/whl/cu124" if prof == "nvidia" else ("https://download.pytorch.org/whl/rocm6.2" if (prof == "amd" and not IS_WIN) else "")
                    if idx:
                        rc = self._run_step([str(mpy), "-m", "pip", "install", "--timeout", "90", "--retries", "3", "--index-url", idx, "torch", "torchaudio"], check=False)
                        if rc != 0:
                            self._run_step([str(mpy), "-m", "pip", "install", "--timeout", "120", "torch", "torchaudio"], check=False)
                    else:
                        self._run_step([str(mpy), "-m", "pip", "install", "--timeout", "120", "torch", "torchaudio"], check=False)
                    self._run_step([str(mpy), "-m", "pip", "install", "--timeout", "90", "-r", str(m_dir / "requirements.txt"), "wandb"], check=False)
                    self._run_step([str(mpy), "-c", "from huggingface_hub import snapshot_download; snapshot_download('OliBomby/Mapperatorinator-v32-mini')"], check=False)

            # 10. Ярлыки на рабочем столе
            self._status(94, "Создаём ярлык…")
            self._create_shortcuts(install_dir)

            # 11. Автозапуск игры
            self._status(98, "Запускаем Rap Karaoke NY…")
            if not self.dry_run:
                subprocess.Popen(
                    [str(vpy), str(install_dir / "rap_karaoke_app.py")],
                    cwd=str(install_dir),
                    creationflags=CREATE_NO_WINDOW,
                )
            self._msg_q.put(("done", None))
        except Exception as e:
            self._log(f"ERROR: {e}")
            self._msg_q.put(("error", str(e)))

    def _create_shortcuts(self, install_dir: Path) -> None:
        if IS_WIN:
            t1 = install_dir / "run_windows.bat"
            t2 = install_dir / "run_windows_fast.bat"
            ps = (
                "$ws = New-Object -ComObject WScript.Shell; "
                f"$s1 = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\Rap Karaoke NY.lnk'); "
                f"$s1.TargetPath = '{t1}'; $s1.WorkingDirectory = '{install_dir}'; $s1.Save(); "
                f"$s2 = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\Rap Karaoke NY (Fast).lnk'); "
                f"$s2.TargetPath = '{t2}'; $s2.WorkingDirectory = '{install_dir}'; $s2.Save()"
            )
            self._run_step(["powershell", "-NoProfile", "-Command", ps], check=False)
        else:
            df = Path.home() / ".local" / "share" / "applications" / "rap-karaoke-ny.desktop"
            txt = (
                "[Desktop Entry]\nType=Application\nName=Rap Karaoke NY\n"
                f"Exec={install_dir / 'run_newyear.sh'}\nPath={install_dir}\n"
                f"Icon={install_dir / 'rap-karaoke-ny.png'}\nTerminal=false\nCategories=AudioVideo;Game;\n"
            )
            self._log(f"write desktop shortcut {df}")
            if not self.dry_run:
                df.parent.mkdir(parents=True, exist_ok=True)
                df.write_text(txt, encoding="utf-8")
                df.chmod(0o755)
                desk = Path.home() / "Desktop"
                if desk.exists():
                    dd = desk / "rap-karaoke-ny.desktop"
                    dd.write_text(txt, encoding="utf-8")
                    dd.chmod(0o755)


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    root = tk.Tk()
    InstallerApp(root, dry_run=dry_run)
    root.mainloop()


if __name__ == "__main__":
    main()
