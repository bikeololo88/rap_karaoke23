"""
mapperatorinator_runner.py — Интеграция OliBomby/Mapperatorinator (osu!mania 4K) в отдельном .venv_mapper.

Не тянет torch/transformers в основное окружение Python 3.14: запускает Mapperatorinator
через subprocess из `.venv_mapper` (Python 3.10/3.11) и сохраняет готовую карту `.osu`
прямо в `~/.cache/rap_karaoke/<hash>_osu_<diff>.osu`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional

BASE_DIR = Path(__file__).resolve().parent
MAPPER_VENV = BASE_DIR / ".venv_mapper"
MAPPER_REPO = BASE_DIR / "vendor" / "Mapperatorinator"
COLAB_NOTEBOOK_SRC = BASE_DIR / "generate_osu_colab.ipynb"
_OSU_HASH_RE = re.compile(r"^([0-9a-f]{32})(?:_osu(?:_[a-z]+)?)?\.osu$", re.IGNORECASE)

# Настройки osu!mania 4K для 5 сложностей проекта (умеренный star rating без 8/с пулемёта!)
DIFF_TO_MAPPER_CFG: dict[str, dict[str, float]] = {
    "chill": {"difficulty": 1.2, "hold_note_ratio": 0.18},
    "easy": {"difficulty": 1.7, "hold_note_ratio": 0.25},
    "normal": {"difficulty": 2.2, "hold_note_ratio": 0.34},
    "hard": {"difficulty": 3.0, "hold_note_ratio": 0.36},
    "chaos": {"difficulty": 4.2, "hold_note_ratio": 0.30},
}
DEFAULT_MAPPER_CONFIG = "v32-mini"


def mapper_python_path() -> Path:
    win_py = MAPPER_VENV / "Scripts" / "python.exe"
    if win_py.exists():
        return win_py
    return MAPPER_VENV / "bin" / "python"


def is_mapper_installed() -> bool:
    """Проверяет, установлены ли отдельное окружение `.venv_mapper` и репозиторий Mapperatorinator."""
    return mapper_python_path().exists() and (MAPPER_REPO / "inference.py").exists()


def generate_osu_4k(
    audio_path: Path,
    track_hash: str,
    cache_dir: Path,
    diff_key: str = "normal",
    device: str = "auto",
    cancel_cb: Optional[Callable[[], bool]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    timeout_s: int = 1200,
    config_name: str = DEFAULT_MAPPER_CONFIG,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
) -> Optional[Path]:
    """
    Генерирует карту osu!mania 4K (.osu) через Mapperatorinator (внешний subprocess в .venv_mapper).
    По умолчанию использует лёгкую модель v32-mini и output_type=[TIMING,MAP] (без SV).
    Подавайте чистый минус (_instrumental.wav / _fast_instrumental.wav), чтобы нейросеть НЕ маппила вокал!
    """
    if not is_mapper_installed() or not audio_path.exists():
        return None

    cfg = DIFF_TO_MAPPER_CFG.get(diff_key, DIFF_TO_MAPPER_CFG["normal"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_osu = cache_dir / f"{track_hash}_osu_{diff_key}.osu"
    tmp_out_dir = Path(tempfile.mkdtemp(prefix="rap_mapper_"))

    cmd = [
        str(mapper_python_path()),
        str(MAPPER_REPO / "inference.py"),
        "--config-name",
        config_name,
        f"audio_path={audio_path}",
        f"output_path={tmp_out_dir}",
        "gamemode=3",
        "keycount=4",
        f"difficulty={cfg['difficulty']}",
        f"hold_note_ratio={cfg['hold_note_ratio']}",
        "hitsounded=true",
        "output_type=[TIMING,MAP]",
        "mania_constraints=true",
        "mania_cleanup=true",
        f"device={device}",
        "precision=fp32",
        "fast_decoder_loop=false",
        "super_timing_fast_loop=false",
        "export_osz=false",
    ]
    if start_ms is not None:
        cmd.append(f"start_time={int(start_ms)}")
    if end_ms is not None:
        cmd.append(f"end_time={int(end_ms)}")

    if log_cb:
        log_cb(f"🎯 Mapperatorinator {config_name} ({diff_key}, star={cfg['difficulty']}, LN={cfg['hold_note_ratio']:.2f})…")

    proc: Optional[subprocess.Popen] = None
    log_path = tmp_out_dir / "mapper.log"
    try:
        with open(log_path, "w", encoding="utf-8", errors="ignore") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(MAPPER_REPO),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
            )
            t_start = time.monotonic()
            last_ping = 0.0
            while proc.poll() is None:
                if cancel_cb and cancel_cb():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return None
                elapsed = time.monotonic() - t_start
                if log_cb and (elapsed - last_ping) >= 5.0:
                    log_cb(f"🎯 Mapperatorinator ({diff_key}, star={cfg['difficulty']})… {int(elapsed)} с")
                    last_ping = elapsed
                if elapsed > timeout_s:
                    proc.terminate()
                    raise TimeoutError(f"Mapperatorinator exceeded {timeout_s}s")
                time.sleep(0.35)

        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-400:] if log_path.exists() else ""
            raise RuntimeError(f"Mapperatorinator exit={proc.returncode}: {tail.strip()}")

        osu_files = sorted(tmp_out_dir.rglob("*.osu"))
        if not osu_files:
            raise RuntimeError("Mapperatorinator completed without producing a .osu file")

        # Валидируем, что файл реально парсится как 4K osu!mania карта
        import beat_engine
        notes = beat_engine.load_osu_4k_notes(osu_files[0], diff_key="chaos")
        if not notes:
            raise RuntimeError("Generated .osu file produced 0 playable 4K notes")

        shutil.copy2(osu_files[0], out_osu)
        # Если сгенерировали для normal — дублируем как общий фолбэк <hash>_osu.osu
        if diff_key == "normal":
            shutil.copy2(osu_files[0], cache_dir / f"{track_hash}_osu.osu")
        return out_osu
    finally:
        shutil.rmtree(tmp_out_dir, ignore_errors=True)


def export_colab_pack(
    items: list[dict],
    cache_dir: Path,
    out_zip: Optional[Path] = None,
    diff_key: str = "normal",
    status_cb: Optional[Callable[[str], None]] = None,
    only_missing: bool = True,
) -> tuple[Path, int]:
    """
    Собирает 1 zip-архив для Google Colab T4 GPU (`rap_karaoke_pack_for_colab.zip`):
    конвертирует `.webm`/`.m4a`/`.opus` в чистый `.mp3` с именем `<orig_md5>.mp3`
    (чтобы хэш 100% совпадал с `rap_karaoke.get_file_hash`!), добавляет `manifest.json`
    и копирует `generate_osu_colab.ipynb` рядом с zip в `~/Downloads`.
    """
    import beat_engine

    downloads_dir = Path.home() / "Downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    if out_zip is None:
        out_zip = downloads_dir / "rap_karaoke_pack_for_colab.zip"

    cfg = DIFF_TO_MAPPER_CFG.get(diff_key, DIFF_TO_MAPPER_CFG["normal"])
    tmp_dir = Path(tempfile.mkdtemp(prefix="rk_colab_pack_"))
    tracks_meta: list[dict] = []
    try:
        for idx, item in enumerate(items, 1):
            src = Path(item.get("path", ""))
            if not src.exists():
                continue
            h = str(item.get("hash", "")).strip()
            if not h:
                continue
            if only_missing and beat_engine.find_osu_4k_chart(cache_dir, h, diff_key=diff_key) is not None:
                continue
            title = str(item.get("title") or src.stem)
            if status_cb:
                status_cb(f"📦 Упаковка [{idx}/{len(items)}]: {title[:28]}…")

            # Предпочитаем чистый минус (AI > fast), чтобы Mapperatorinator НЕ маппил рэп-вокал!
            audio_src = src
            for inst_cand in (cache_dir / f"{h}_instrumental.wav", cache_dir / f"{h}_fast_instrumental.wav"):
                if inst_cand.exists() and inst_cand.stat().st_size > 100_000:
                    audio_src = inst_cand
                    break

            dst_name = f"{h}.mp3" if audio_src.suffix.lower() != ".ogg" else f"{h}.ogg"
            dst_path = tmp_dir / dst_name
            if audio_src.suffix.lower() in (".mp3", ".ogg"):
                shutil.copy2(audio_src, dst_path)
            else:
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(audio_src), "-vn", "-ar", "44100", "-b:a", "192k", str(dst_path)],
                    check=True,
                )
            tracks_meta.append({
                "hash": h,
                "file": dst_name,
                "title": title,
            })

        if not tracks_meta:
            return out_zip, 0

        manifest = {
            "difficulty": cfg["difficulty"],
            "hold_note_ratio": cfg["hold_note_ratio"],
            "diff_key": diff_key,
            "tracks": tracks_meta,
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        tmp_zip = out_zip.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(tmp_dir / "manifest.json", arcname="manifest.json")
            for t in tracks_meta:
                fp = tmp_dir / t["file"]
                zf.write(fp, arcname=t["file"])
        tmp_zip.replace(out_zip)

        # Кладём свежую копию Colab-блокнота рядом с архивом для удобства
        if COLAB_NOTEBOOK_SRC.exists() and out_zip.parent == downloads_dir:
            shutil.copy2(COLAB_NOTEBOOK_SRC, downloads_dir / COLAB_NOTEBOOK_SRC.name)

        return out_zip, len(tracks_meta)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def import_osu_from_zip(zip_path: Path, cache_dir: Path) -> int:
    """
    Безопасно (без zip-slip) валидирует и импортирует все `.osu 4K` из zip-архива в `cache_dir`.
    Возвращает количество успешно подключённых карт.
    """
    import beat_engine

    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        return 0
    cache_dir.mkdir(parents=True, exist_ok=True)
    imported = 0
    with tempfile.TemporaryDirectory(prefix="rk_osu_imp_") as td:
        td_p = Path(td)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                fname = Path(info.filename).name
                if not fname.lower().endswith(".osu"):
                    continue
                m = _OSU_HASH_RE.match(fname)
                if not m:
                    continue
                target_tmp = td_p / fname
                target_tmp.write_bytes(zf.read(info))
                notes = beat_engine.load_osu_4k_notes(target_tmp, diff_key="chaos")
                if not notes:
                    continue
                dst = cache_dir / fname
                shutil.copy2(target_tmp, dst)
                # Если пришёл <hash>_osu_<diff>.osu — нормализуем при отсутствии базового <hash>_osu.osu
                base_osu = cache_dir / f"{m.group(1).lower()}_osu.osu"
                if not base_osu.exists():
                    shutil.copy2(target_tmp, base_osu)
                imported += 1
    return imported


def scan_and_auto_import_downloads(
    cache_dir: Path,
    downloads_dir: Optional[Path] = None,
    state_file: Optional[Path] = None,
) -> tuple[int, str]:
    """
    Следит за `~/Downloads`: как только догрузится `rap_karaoke_osu_charts*.zip`
    или `<md5>_osu.osu`, валидирует и автоматически закидывает карты в `cache_dir`.
    """
    import beat_engine

    if downloads_dir is None:
        downloads_dir = Path.home() / "Downloads"
    if not downloads_dir.exists():
        return 0, ""
    if state_file is None:
        state_file = cache_dir / "osu_imports.json"

    try:
        seen: dict[str, list[float]] = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    except Exception:
        seen = {}

    total_imp = 0
    last_src = ""
    dirty = False

    candidates = sorted(
        list(downloads_dir.glob("rap_karaoke_osu_charts*.zip")) + list(downloads_dir.glob("*_osu*.osu")),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
    )
    for p in candidates:
        if not p.is_file():
            continue
        # Не трогаем недокачанные файлы браузера
        if Path(str(p) + ".part").exists() or Path(str(p) + ".crdownload").exists():
            continue
        st = p.stat()
        sig = [round(st.st_mtime, 2), int(st.st_size)]
        if seen.get(p.name) == sig or st.st_size < 32:
            continue

        cnt = 0
        if p.suffix.lower() == ".zip":
            cnt = import_osu_from_zip(p, cache_dir)
        elif p.suffix.lower() == ".osu":
            m = _OSU_HASH_RE.match(p.name)
            if m:
                notes = beat_engine.load_osu_4k_notes(p, diff_key="chaos")
                if notes:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, cache_dir / p.name)
                    base_osu = cache_dir / f"{m.group(1).lower()}_osu.osu"
                    if not base_osu.exists():
                        shutil.copy2(p, base_osu)
                    cnt = 1

        if cnt > 0:
            total_imp += cnt
            last_src = p.name
            seen[p.name] = sig
            dirty = True

    if dirty:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            state_file.write_text(json.dumps(seen, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    return total_imp, last_src
