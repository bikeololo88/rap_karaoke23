#!/usr/bin/env python3
"""
Rap Karaoke — GUI App
=====================
Полноценное приложение: очередь, лидерборд, микрофон, оценка,
пульсирующий фон, голосовые команды, скачивание через yt-dlp.

Зависимости (к существующим из rap_karaoke.py):
    pip install PyQt6 sounddevice soundfile yt-dlp

Запуск:
    python rap_karaoke_app.py

rap_karaoke.py должен лежать рядом.
"""

import sys, os, re, json, time, threading, subprocess, hashlib, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional
from datetime import datetime
from collections import deque
import numpy as np

# ── PyQt6 ──────────────────────────────────────────────────────────────────
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QListWidget, QListWidgetItem,
    QDialog, QDialogButtonBox, QTextEdit, QProgressBar, QSplitter,
    QFileDialog, QMessageBox, QLineEdit, QComboBox, QCheckBox,
    QGroupBox, QTabWidget, QStatusBar, QScrollArea, QSizePolicy,
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QRect, QPointF
from PyQt6.QtGui import (
    QPainter, QColor, QFont, QPen, QBrush, QLinearGradient,
    QPainterPath, QFontMetrics, QKeyEvent, QIcon,
)

# ── Audio ───────────────────────────────────────────────────────────────────
try:
    import soundfile as sf
except ImportError:
    print("⚠️  soundfile не установлен — pip install soundfile")

AUDIO_OK = False
if 'sf' in locals():
    try:
        import sounddevice as sd
        AUDIO_OK = True
    except Exception as e:
        print(f"⚠️ Ошибка инициализации sounddevice: {e}")
        print("   Микрофон и воспроизведение в реальном времени (GUI) отключены.")

# ── Backend ─────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
try:
    import rap_karaoke as bk
    BACKEND_OK = True
except ImportError:
    BACKEND_OK = False
    print("⚠️  rap_karaoke.py не найден рядом с приложением!")

from beat_engine import (
    CHART_CACHE_VER,
    DIFFICULTIES,
    LANES,
    LANE_ARROWS,
    build_beat_chart,
    find_osu_4k_chart,
    load_osu_4k_notes,
)
from haute42_driver import GAMEPAD_PRESETS, Haute42Controller, PRESETS
import mapperatorinator_runner
from newyear_stage import DuoResultsDialog, DuoStageWindow
from tekken_arena import TowerManager, TowersPanel
from rza_sounds import RzaSoundBank

# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS & STYLE
# ══════════════════════════════════════════════════════════════════════════════
APP_DIR = Path.home() / ".cache" / "rap_karaoke"
KARAOKE_VIDEOS_DIR = Path.home() / "Karaoke"
DOWNLOADS_DIR = KARAOKE_VIDEOS_DIR / "Downloads"

APP_DIR.mkdir(parents=True, exist_ok=True)
KARAOKE_VIDEOS_DIR.mkdir(exist_ok=True)
DOWNLOADS_DIR.mkdir(exist_ok=True)

LEADERBOARD_FILE = APP_DIR / "leaderboard.json"
QUEUE_FILE       = APP_DIR / "queue.json"
SETTINGS_FILE    = APP_DIR / "settings.json"

DARK_STYLE = """
QMainWindow, QDialog, QWidget {
    background-color: #0b1022;
    color: #e6ecff;
    font-family: 'DejaVu Sans', 'Noto Sans', Arial, sans-serif;
    font-size: 13px;
}
QPushButton {
    background-color: #151e3b;
    color: #e6ecff;
    border: 1px solid #2f4070;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: bold;
}
QPushButton:hover  { background-color: #1e2a50; border-color: #ffd93d; color: #ffd93d; }
QPushButton:pressed { background-color: #ffd93d; color: #090d1a; }
QPushButton:disabled { color: #435075; border-color: #1a2342; }
QPushButton:checked { background-color: #2df08a; color: #081218; border-color: #2df08a; }
QSlider::groove:horizontal { height:4px; background:#243159; border-radius:2px; }
QSlider::handle:horizontal { width:15px; height:15px; background:#ffd93d; border-radius:7px; margin:-5px 0; }
QSlider::sub-page:horizontal { background:#ffd93d; border-radius:2px; }
QListWidget {
    background:#10172f; border:1px solid #2b3c68; border-radius:8px; color:#e6ecff;
    outline: none;
}
QListWidget::item { padding: 6px 10px; }
QListWidget::item:selected { background:#1d2b52; color:#ffd93d; }
QListWidget::item:hover { background:#162040; }
QLabel { color: #e6ecff; }
QLineEdit {
    background:#10172f; border:1px solid #2f4070; border-radius:7px;
    padding:6px 10px; color:#ffffff;
}
QLineEdit:focus { border-color: #ffd93d; }
QTextEdit { background:#10172f; border:1px solid #2f4070; color:#e6ecff; border-radius:7px; }
QProgressBar {
    border:1px solid #2f4070; border-radius:5px; background:#090d1c;
    color:#e6ecff; text-align:center; height:18px;
}
QProgressBar::chunk { background:#ffd93d; border-radius:4px; }
QTabWidget::pane   { border:1px solid #2b3c68; border-radius:0 8px 8px 8px; background:#0d1328; }
QTabBar::tab       { background:#111936; color:#8b9bc9; padding:9px 20px; margin-right:3px; border-radius:6px 6px 0 0; font-weight:bold; }
QTabBar::tab:selected { background:#1d2952; color:#ffd93d; }
QTabBar::tab:hover    { background:#162042; color:#d0dcff; }
QComboBox {
    background:#151e3b; border:1px solid #2f4070; border-radius:7px;
    padding:5px 10px; color:#e6ecff;
}
QComboBox::drop-down { border:none; }
QComboBox QAbstractItemView { background:#111936; color:#e6ecff; selection-background-color:#20305e; }
QGroupBox { border:1px solid #2b3c68; border-radius:8px; margin-top:12px; padding:10px; color:#9eb0e0; }
QGroupBox::title   { subcontrol-origin:margin; left:12px; padding:0 6px; color:#ffd93d; font-weight:bold; }
QScrollBar:vertical { width:8px; background:#090d1c; }
QScrollBar::handle:vertical { background:#2f4070; border-radius:4px; min-height:20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QSplitter::handle { background:#2f4070; }
QStatusBar { background:#080c1a; color:#8ca0d4; border-top:1px solid #1e294a; }
"""


# ══════════════════════════════════════════════════════════════════════════════
#  SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
def _seed_bundled_osu() -> None:
    """Если рядом с программой лежит папка bundled_osu/, разово докидываем готовые .osu в кэш."""
    import shutil
    b_dir = Path(__file__).resolve().parent / "bundled_osu"
    if not b_dir.exists():
        return
    APP_DIR.mkdir(parents=True, exist_ok=True)
    for src in b_dir.glob("*_osu*.osu"):
        dst = APP_DIR / src.name
        if not dst.exists():
            try:
                shutil.copy2(src, dst)
            except Exception:
                pass


def load_settings() -> dict:
    # На свежей установке с видеокартой NVIDIA/AMD сразу включаем полную «Суперпрокачку» (UVR AI + medium Whisper)!
    has_gpu = bool(BACKEND_OK and bk.gpu().backend in ("nvidia", "amd"))
    defaults = {
        "model": "medium" if has_gpu else "tiny",
        "lang": "ru",
        "words_per_line": 6,
        "player_name": "МС Саня",
        "player1_name": "МС Саня",
        "player2_name": "Битмейкер",
        "beat_difficulty": "normal",
        "beat_density": 1.0,
        "scroll_scale": 1.0,
        "window_scale": 1.0,
        "duo_mode": True,
        "stem_mode": "studio" if has_gpu else "fast",
        "highway_mode": "gh4",
        "audio_offset_ms": 0,
        "soft_spam": False,
        "battle_sabotage": True,
        "auto_select_lyrics": True,
    }
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    defaults.update(loaded)
        except Exception:
            pass
    return defaults

def save_settings(s: dict):
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(s, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
#  LEADERBOARD & QUEUE
# ══════════════════════════════════════════════════════════════════════════════
class Leaderboard:
    def __init__(self):
        self.data: dict = {}
        if LEADERBOARD_FILE.exists():
            try:
                with open(LEADERBOARD_FILE, encoding="utf-8") as f:
                    self.data = json.load(f)
            except Exception:
                pass

    def save(self):
        with open(LEADERBOARD_FILE, 'w', encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def add(self, track_hash: str, track_name: str, player: str, score: float):
        if track_hash not in self.data:
            self.data[track_hash] = {"name": track_name, "scores": []}
        self.data[track_hash]["scores"].append({
            "player": player,
            "score": round(score, 1),
            "team_score": int(round(score)),
            "duo_mode": False,
            "date": datetime.now().strftime("%d.%m %H:%M"),
        })
        self.data[track_hash]["scores"].sort(key=lambda x: x.get("team_score", x.get("score", 0)), reverse=True)
        self.data[track_hash]["scores"] = self.data[track_hash]["scores"][:20]
        self.save()

    def add_duo(self, summary: dict):
        th = summary.get("track_hash") or "unknown"
        tname = summary.get("track_name") or "Трек"
        if th not in self.data:
            self.data[th] = {"name": tname, "scores": []}
        self.data[th]["name"] = tname
        entry = {
            "duo_mode": bool(summary.get("duo_mode", True)),
            "p1_name": summary.get("p1_name", "МС"),
            "p2_name": summary.get("p2_name", "Битмейкер"),
            "player": f"{summary.get('p1_name', 'МС')} + {summary.get('p2_name', 'Бит')}" if summary.get("duo_mode", True) else summary.get("p1_name", "МС"),
            "team_score": int(summary.get("team_score", 0)),
            "score": int(summary.get("team_score", 0)),
            "p1_score": round(float(summary.get("p1_score", 0.0)), 1),
            "p2_score": int(summary.get("p2_score", 0)),
            "p2_accuracy": round(float(summary.get("p2_accuracy", 0.0)), 1),
            "max_combo": int(summary.get("max_combo", 0)),
            "rza_fails": int(summary.get("rza_fails", 0)),
            "difficulty": summary.get("difficulty", "normal"),
            "date": datetime.now().strftime("%d.%m %H:%M"),
        }
        self.data[th]["scores"].append(entry)
        self.data[th]["scores"].sort(key=lambda x: x.get("team_score", x.get("score", 0)), reverse=True)
        self.data[th]["scores"] = self.data[th]["scores"][:25]
        self.save()

    def clear(self):
        self.data = {}
        self.save()

    def all_scores(self, duo_only: bool = False) -> list[dict]:
        out = []
        for h, e in self.data.items():
            for s in e.get("scores", []):
                if duo_only and not s.get("duo_mode", False):
                    continue
                out.append({**s, "track": e.get("name", "?"), "track_hash": h})
        return sorted(out, key=lambda x: x.get("team_score", x.get("score", 0)), reverse=True)

    def track_scores(self, h: str) -> list[dict]:
        return self.data.get(h, {}).get("scores", [])


class TrackQueue:
    def __init__(self):
        self.items: list[dict] = []
        self.current = 0
        self._load()

    def _load(self):
        if QUEUE_FILE.exists():
            try:
                d = json.load(open(QUEUE_FILE, encoding="utf-8"))
                raw_items = [i for i in d.get("items", []) if Path(i.get("path", "")).exists()]
                changed = False
                for i in raw_items:
                    # Миграция старого 8-символьного хэша на полный MD5 бэкенда
                    if BACKEND_OK and len(i.get("hash", "")) < 16:
                        try:
                            i["hash"] = bk.get_file_hash(Path(i["path"]))
                            changed = True
                        except Exception:
                            pass
                    # Авто-починка старых записей формата "Лейбл / Артист - Трек" (как Dead Dynasty - PHARAOH - Caramel)
                    if BACKEND_OK and " - " in str(i.get("title", "")):
                        ga, gt = bk.guess_meta(Path(i["path"]).name)
                        if ga and gt and gt != i.get("title"):
                            i["artist"] = ga
                            i["title"] = gt
                            changed = True
                self.items = raw_items
                self.current = min(d.get("current", 0), max(0, len(self.items) - 1))
                if changed:
                    self.save()
            except Exception:
                pass

    def save(self):
        with open(QUEUE_FILE, 'w', encoding="utf-8") as f:
            json.dump({"items": self.items, "current": self.current}, f, ensure_ascii=False)

    def add(self, path: str, artist: str = "", title: str = "") -> dict:
        if BACKEND_OK:
            h = bk.get_file_hash(Path(path))
        else:
            h = hashlib.md5(open(path, 'rb').read(65536)).hexdigest()

        item = {"path": path, "artist": artist, "title": title or Path(path).stem, "hash": h}
        self.items.append(item)
        self.save()
        return item

    def add_unique(self, path: str, artist: str = "", title: str = "") -> bool:
        norm = str(Path(path).resolve())
        for it in self.items:
            try:
                if str(Path(it["path"]).resolve()) == norm:
                    return False
            except Exception:
                pass
        self.add(path, artist, title)
        return True

    def remove(self, idx:int):
        if 0 <= idx < len(self.items):
            self.items.pop(idx)
            self.current = min(self.current, max(0,len(self.items)-1))
            self.save()

    def move(self, idx:int, delta:int):
        j = idx+delta
        if 0 <= idx < len(self.items) and 0 <= j < len(self.items):
            self.items[idx],self.items[j] = self.items[j],self.items[idx]
            self.save()

    def current_item(self) -> Optional[dict]:
        return self.items[self.current] if self.items and self.current < len(self.items) else None

    def stem_tier(self, item: dict) -> Optional[str]:
        h = item.get("hash", "")
        if not h or not BACKEND_OK:
            return None
        if not (APP_DIR / f"{h}_timings.json").exists():
            return None
        stems = bk.best_cached_stems(h)
        return stems[2] if stems else None

    def is_processed(self, item: dict) -> bool:
        return self.stem_tier(item) is not None


# ══════════════════════════════════════════════════════════════════════════════
#  LYRICS CANDIDATES  (LRCLIB → Genius → amalgama)
# ══════════════════════════════════════════════════════════════════════════════
_CYR_LAT_MAP = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "",
    "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
})


def _match_tokens(s: str) -> set[str]:
    low = (s or "").lower().replace("ё", "е")
    low = re.sub(r"\(.*?\)|\[.*?\]", " ", low)
    low_lat = re.sub(r"[^a-z0-9]+", " ", low.translate(_CYR_LAT_MAP))
    raw = re.sub(r"[^a-zа-я0-9]+", " ", low)
    stop = {"the", "a", "an", "feat", "ft", "prod", "by", "remix", "live", "official", "audio", "video", "lyrics", "freestyle"}
    toks = {t for t in (raw.split() + low_lat.split()) if len(t) >= 2 and t not in stop}
    return toks


def _title_artist_match(cand_artist: str, cand_title: str, req_artist: str, req_title: str) -> tuple[bool, int]:
    """Проверяет, что найденный текст реально относится к нужному треку (отсеивает чужие песни вроде Dezza вместо Caramel)."""
    rt = _match_tokens(req_title)
    ct = _match_tokens(cand_title)
    if not rt:
        return True, 1
    # Прямое пересечение или близкое префиксное совпадение (карамель/karamel/caramel)
    title_hits = len(rt & ct)
    if title_hits == 0:
        for r_tok in rt:
            for c_tok in ct:
                if len(r_tok) >= 4 and len(c_tok) >= 4 and (r_tok[:4] == c_tok[:4] or r_tok.lstrip("ck") == c_tok.lstrip("ck")):
                    title_hits += 1
                    break
    if title_hits == 0:
        return False, 0
    ra = _match_tokens(req_artist)
    ca = _match_tokens(cand_artist)
    art_hits = len(ra & ca) if ra else 0
    score = title_hits * 10 + art_hits * 4 - max(0, len(ct) - len(rt))
    return True, score


def fetch_candidates(
    artist: str,
    title: str,
    progress_cb: Optional[callable] = None,
    track_dur: float = 0.0,
    path_hint: str = "",
) -> list[dict]:
    if not BACKEND_OK:
        return []
    # Нормализуем "Лейбл - Артист - Трек" если старый элемент очереди ещё не перепарсился
    if " - " in (title or ""):
        ga, gt = bk.guess_meta(f"{artist} - {title}.mp3" if artist else f"{title}.mp3")
        if ga and gt:
            artist, title = ga, gt

    out = []
    live_track = bk.is_live_or_freestyle(f"{path_hint} {title}")
    # 1. LRCLIB — несколько результатов с проверкой длительности И названия трека
    try:
        r = bk._req("https://lrclib.net/api/search", params={"track_name": title, "artist_name": artist})
        if r:
            rows = r.json() or []
            if rows and progress_cb:
                progress_cb("     ✓ LRCLIB: найдено")
            elif progress_cb:
                progress_cb("     ✗ LRCLIB: нет результатов")
            for h in rows[:8]:
                c_title = h.get("trackName", "") or ""
                c_artist = h.get("artistName", "") or ""
                ok_m, m_score = _title_artist_match(c_artist, c_title, artist, title)
                if not ok_m:
                    continue
                hit_dur = float(h.get("duration") or 0.0)
                dur_mismatch = (track_dur > 5.0 and hit_dur > 5.0 and abs(hit_dur - track_dur) > 6.5)
                trust_lrc = not live_track and not dur_mismatch
                words = bk._parse_lrc(h["syncedLyrics"]) if (trust_lrc and h.get("syncedLyrics")) else []
                plain = (h.get("plainLyrics") or "").strip()
                if not plain and h.get("syncedLyrics"):
                    plain = re.sub(r"\[\d+:\d+(?:\.\d+)?\]|<\d+:\d+(?:\.\d+)?>", "", h["syncedLyrics"]).strip()
                if words or plain:
                    src = "LRCLIB" if words else "LRCLIB текст"
                    out.append({
                        "source": src,
                        "title": c_title or title,
                        "artist": c_artist or artist,
                        "synced": bool(words),
                        "words": words,
                        "plain": plain,
                        "duration": hit_dur,
                        "preview": (plain or "")[:350],
                        "_score": (100 if words else 0) + (20 if not dur_mismatch else -20) + m_score,
                    })
        else:
            if progress_cb:
                progress_cb("     ✗ LRCLIB: ошибка запроса")
    except Exception:
        pass
    # 2. Genius (пропускаем лишний скрапинг, если LRCLIB уже дал точный synced LRC!)
    has_synced_lrc = any(c.get("synced") for c in out)
    if len(out) < 4 and not has_synced_lrc:
        try:
            hits = []
            seen_paths: set[str] = set()
            for q in bk.genius_search_queries(artist, title):
                r = bk._req("https://genius.com/api/search/multi", params={"q": q})
                if not r:
                    continue
                for sec in r.json().get("response", {}).get("sections", []):
                    if sec.get("type") not in ("top_hit", "song"):
                        continue
                    for h in sec.get("hits", []):
                        res = h.get("result") or {}
                        p = res.get("path")
                        if not (p and "lyrics" in p.lower() and p not in seen_paths):
                            continue
                        ok_m, m_score = _title_artist_match(
                            res.get("primary_artist", {}).get("name", ""),
                            res.get("title", ""),
                            artist,
                            title,
                        )
                        if ok_m:
                            seen_paths.add(p)
                            hits.append((m_score, h))
                if hits:
                    break
            hits.sort(key=lambda x: x[0], reverse=True)
            hits = hits[:3]
            if hits:
                if progress_cb:
                    progress_cb("     ✓ Genius: найдено")
                for m_score, hit in hits:
                    res = hit.get("result", {})
                    page = bk._req("https://genius.com" + res.get("path", ""))
                    if page:
                        from bs4 import BeautifulSoup
                        soup = BeautifulSoup(page.text, "html.parser")
                        cs = soup.find_all("div", attrs={"data-lyrics-container": "true"})
                        if cs:
                            plain = bk._clean("\n".join(c.get_text("\n") for c in cs))
                            if len(plain) > 80:
                                out.append({
                                    "source": "Genius",
                                    "title": res.get("title", title),
                                    "artist": res.get("primary_artist", {}).get("name", artist),
                                    "synced": False,
                                    "words": [],
                                    "plain": plain,
                                    "duration": 0.0,
                                    "preview": plain[:350],
                                    "_score": m_score,
                                })
            elif progress_cb:
                progress_cb("     ✗ Genius: нет точных совпадений")
        except Exception:
            pass
    out.sort(key=lambda c: c.get("_score", 0), reverse=True)
    for c in out:
        c.pop("_score", None)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  THREADS
# ══════════════════════════════════════════════════════════════════════════════
class ProcessingThread(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, item:dict, settings:dict):
        super().__init__()
        self.item     = item
        self.settings = settings
        self._cancel  = False

    def cancel(self): self._cancel = True

    def run(self):
        try:
            path = Path(self.item["path"])
            h = bk.get_file_hash(path)
            artist = self.item.get("artist", "")
            title = self.item.get("title", path.stem)
            stem_mode = self.settings.get("stem_mode", "fast")
            model = self.settings.get("model", "tiny")
            if stem_mode != "studio" and model in ("medium", "large", "large-v3"):
                model = "tiny"
            lang = self.settings.get("lang", "ru")

            # Пробуем заранее узнать длительность трека (занимает <1 мс) и запускаем поиск текста
            # параллельно с разделением дорожек!
            try:
                import soundfile as sf
                src_dur = float(sf.info(str(path)).duration)
            except Exception:
                src_dur = 0.0
            if src_dur <= 1.0:
                try:
                    pr = subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                        capture_output=True, text=True, timeout=5,
                    )
                    if pr.returncode == 0 and pr.stdout.strip():
                        src_dur = float(pr.stdout.strip())
                except Exception:
                    pass

            def _separate_job():
                cached = bk.best_cached_stems(h)
                if cached and (stem_mode != "studio" or cached[2] == "ai"):
                    self.progress.emit(f"⚡ Найдены готовые дорожки ({cached[2].upper()})…")
                    return cached[0], cached[1]
                if stem_mode == "studio":
                    self.progress.emit("🎛  Студия UVR AI: отделяем вокал от минуса…")
                    return bk.separate_stems(path, h, cancel_cb=lambda: self._cancel)
                if stem_mode == "raw":
                    self.progress.emit("♪  Готовим трек (оригинал + бэк-вокал)…")
                    return bk.separate_stems_passthru(path, h)
                self.progress.emit("⚡ Быстрый DSP: убираем центральный вокал (<2 сек)…")
                return bk.separate_stems_fast(path, h)

            def _lyrics_job():
                self.progress.emit("🔍  Ищем текст (LRCLIB / Genius параллельно с DSP)…")
                return fetch_candidates(
                    artist, title, progress_cb=self.progress.emit, track_dur=src_dur, path_hint=path.stem
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_stems = pool.submit(_separate_job)
                fut_cands = pool.submit(_lyrics_job)
                voc, inst = fut_stems.result()
                candidates = fut_cands.result()

            if self._cancel:
                return

            force_whisper = bool(self.item.get("force_whisper")) or bk.is_live_or_freestyle(f"{path.stem} {title}")
            pre_timed = (
                candidates[0]["words"]
                if (not force_whisper and candidates and candidates[0].get("words"))
                else None
            )
            plain = candidates[0]["plain"] if candidates else None
            if pre_timed:
                self.progress.emit("⚡ Найдены точные LRC-тайминги (без Whisper)!")
            elif force_whisper:
                self.progress.emit(f"🎤 Лайв/фристайл трек: снимаем реальные тайминги ({model})…")
            else:
                self.progress.emit(f"⚙️  Выравниваем слова по голосу ({model})…")
            words = bk.get_timings(voc, h, pre_timed, plain, model, lang, no_align=False, force_whisper=force_whisper)
            self.item["force_whisper"] = False

            if not words:
                self.error.emit("Не удалось получить тайминги слов")
                return

            self.finished.emit({
                "vocals": str(voc),
                "instrumental": str(inst),
                "words": words,
                "candidates": candidates,
                "file_hash": h,
                "artist": artist,
                "title": title,
            })
        except Exception as e:
            import traceback
            self.error.emit(f"{e}\n{traceback.format_exc()[-600:]}")


class BackgroundAiThread(QThread):
    """Тихо прокачивает очередь до студийного UVR AI + LRC/Whisper, пока пользователь в меню."""

    status = pyqtSignal(str)
    track_upgraded = pyqtSignal()

    def __init__(self, items: list[dict], settings: dict):
        super().__init__()
        self.items = list(items)
        self.settings = dict(settings)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        if not BACKEND_OK:
            return
        total = len(self.items)
        diff_key = str(self.settings.get("beat_difficulty", "normal"))
        mapper_ok = mapperatorinator_runner.is_mapper_installed()
        for idx, item in enumerate(self.items, 1):
            if self._cancel:
                break
            path = Path(item.get("path", ""))
            if not path.exists():
                continue
            h = item.get("hash") or bk.get_file_hash(path)
            cached = bk.best_cached_stems(h)
            has_ai = bool(cached and cached[2] == "ai")
            has_timings = (APP_DIR / f"{h}_timings.json").exists()
            has_osu = find_osu_4k_chart(APP_DIR, h, diff_key=diff_key) is not None
            if has_ai and has_timings and (not mapper_ok or has_osu):
                continue

            title = item.get("title") or path.stem
            artist = item.get("artist", "")
            try:
                voc = cached[0] if cached else None
                inst = cached[1] if cached else None
                if not has_ai:
                    self.status.emit(f"🎛 AI-прокачка [{idx}/{total}]: {title[:28]}…")
                    voc, inst = bk.separate_stems(path, h, cancel_cb=lambda: self._cancel)
                    if self._cancel:
                        break
                if not has_timings and voc is not None:
                    cands = fetch_candidates(artist, title)
                    pre = cands[0]["words"] if cands and cands[0].get("words") else None
                    plain = cands[0]["plain"] if cands else None
                    lang = self.settings.get("lang", "ru")
                    bk.get_timings(voc, h, pre, plain, "tiny", lang, no_align=False)
                if mapper_ok and not has_osu and not self._cancel:
                    # Подаём чистый минус (AI > fast), чтобы Mapperatorinator не маппил рэп-вокал!
                    src_audio = path
                    for inst_cand in (APP_DIR / f"{h}_instrumental.wav", APP_DIR / f"{h}_fast_instrumental.wav"):
                        if inst_cand.exists() and inst_cand.stat().st_size > 100_000:
                            src_audio = inst_cand
                            break
                    mapperatorinator_runner.generate_osu_4k(
                        src_audio,
                        h,
                        APP_DIR,
                        diff_key=diff_key,
                        cancel_cb=lambda: self._cancel,
                        log_cb=self.status.emit,
                    )
                self.track_upgraded.emit()
            except Exception as e:
                if self._cancel:
                    break
                self.status.emit(f"⚠️ AI-пропуск {title[:20]}: {str(e)[:50]}")
        if not self._cancel:
            if mapper_ok:
                self.status.emit("✅ Вся очередь прокачана (UVR AI + Mapperatorinator .osu 4K)!")
            else:
                self.status.emit("✅ UVR AI готов! Для AI-карт .osu 4K: setup_mapperatorinator.sh или перетащи .osu в очередь")


class AutoWarmThread(QThread):
    """Фоновый прогрев очереди: быстрый DSP + параллельный LRC + BeatChart для мгновенного старта."""

    status = pyqtSignal(str)
    track_warmed = pyqtSignal()

    def __init__(self, items: list[dict], settings: dict):
        super().__init__()
        self.items = [dict(i) for i in items]
        self.settings = dict(settings)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        if not BACKEND_OK:
            return
        diff_key = self.settings.get("beat_difficulty", "normal")
        density = float(self.settings.get("beat_density", 1.0))
        lang = self.settings.get("lang", "ru")
        for item in self.items:
            if self._cancel:
                break
            path = Path(item.get("path", ""))
            if not path.exists():
                continue
            h = item.get("hash") or bk.get_file_hash(path)
            stems = bk.best_cached_stems(h)
            timings_ok = (APP_DIR / f"{h}_timings.json").exists()
            d_tag = int(round(density * 100))
            chart_ok = (APP_DIR / f"{h}_chart_{diff_key}_d{d_tag}_{CHART_CACHE_VER}.json").exists()
            if stems and timings_ok and chart_ok:
                continue
            title = item.get("title") or path.stem
            artist = item.get("artist", "")
            try:
                self.status.emit(f"⚡ Прогрев трека: {title[:30]}…")
                def _dsp():
                    return (stems[0], stems[1]) if stems else bk.separate_stems_fast(path, h)
                def _lyr():
                    if timings_ok:
                        return None
                    return fetch_candidates(artist, title, path_hint=path.stem)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fs = pool.submit(_dsp)
                    fl = pool.submit(_lyr)
                    voc, inst = fs.result()
                    cands = fl.result()
                if self._cancel:
                    break
                if not timings_ok and cands is not None:
                    force_w = bk.is_live_or_freestyle(f"{path.stem} {title}")
                    pre = cands[0]["words"] if (not force_w and cands and cands[0].get("words")) else None
                    plain = cands[0]["plain"] if cands else None
                    bk.get_timings(voc, h, pre, plain, "tiny", lang, no_align=False, force_whisper=force_w)
                if not self._cancel and not chart_ok:
                    build_beat_chart(inst, h, diff_key, cache_dir=APP_DIR, density=density)
                self.track_warmed.emit()
                self.status.emit(f"✓ Прогрет: {title[:30]} (старт 0с)")
            except Exception:
                pass


class SearchThread(QThread):
    """Ищет несколько вариантов на YT без скачивания."""
    results  = pyqtSignal(list)   # list of dicts
    error    = pyqtSignal(str)

    def __init__(self, query: str):
        super().__init__()
        self.query = query

    def run(self):
        try:
            r = subprocess.run(
                ["yt-dlp", f"ytsearch8:{self.query}",
                 "--flat-playlist", "--dump-json", "--no-playlist"],
                capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                self.error.emit(r.stderr[-200:]); return
            items = []
            for line in r.stdout.strip().splitlines():
                try:
                    d = json.loads(line)
                    dur = d.get("duration") or 0
                    mins, secs = divmod(int(dur), 60)
                    items.append({
                        "id":      d.get("id",""),
                        "url":     d.get("url") or f"https://www.youtube.com/watch?v={d.get('id','')}",
                        "title":   d.get("title","?"),
                        "channel": d.get("channel") or d.get("uploader",""),
                        "duration":f"{mins}:{secs:02d}",
                        "views":   d.get("view_count", 0),
                    })
                except: pass
            self.results.emit(items)
        except FileNotFoundError:
            self.error.emit("yt-dlp не установлен:\npip install yt-dlp")
        except Exception as e:
            self.error.emit(str(e))


class DownloadThread(QThread):
    progress = pyqtSignal(str)
    progress_pct = pyqtSignal(int, str)
    finished = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, url_or_query: str, out_dir: str, is_url: bool = False):
        super().__init__()
        self.url_or_query = url_or_query
        self.out_dir      = out_dir
        self.is_url       = is_url

    def run(self):
        target = self.url_or_query if self.is_url else f"ytsearch1:{self.url_or_query}"
        self.progress.emit("⬇ Скачиваем bestaudio…")
        self.progress_pct.emit(0, self.url_or_query[:36])
        tmpl = str(Path(self.out_dir) / "%(artist,uploader)s - %(title)s.%(ext)s")
        try:
            import yt_dlp
        except ImportError:
            # Фолбэк через CLI без перекодирования в MP3
            try:
                r = subprocess.run(
                    ["yt-dlp", target, "-f", "bestaudio/best",
                     "-o", tmpl, "--print", "after_move:filepath", "--no-playlist"],
                    capture_output=True, text=True, timeout=300,
                )
                if r.returncode != 0:
                    self.error.emit(r.stderr[-300:]); return
                filepath = (r.stdout.strip().splitlines() or [""])[-1]
                if filepath and Path(filepath).exists():
                    self.finished.emit(filepath)
                else:
                    self.error.emit("Файл не найден после загрузки")
            except Exception as e:
                self.error.emit(str(e))
            return

        try:
            last_pct = [-1]

            def _hook(d: dict):
                st = d.get("status")
                if st == "downloading":
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    done = d.get("downloaded_bytes") or 0
                    pct = int(min(99, done * 100 / total)) if total > 0 else 0
                    if pct != last_pct[0]:
                        last_pct[0] = pct
                        name = Path(d.get("filename") or self.url_or_query).stem[:32]
                        self.progress_pct.emit(pct, name)
                        self.progress.emit(f"⬇ {pct}%  {name}")
                elif st == "finished":
                    self.progress_pct.emit(100, "Готово")

            opts = {
                "format": "bestaudio/best",
                "outtmpl": tmpl,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "progress_hooks": [_hook],
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target, download=True)
                if info and "entries" in info:
                    entries = [e for e in (info.get("entries") or []) if e]
                    info = entries[0] if entries else None
                if not info:
                    self.error.emit("Ничего не найдено на YouTube")
                    return
                req_dl = info.get("requested_downloads") or []
                filepath = req_dl[0].get("filepath") if req_dl else ydl.prepare_filename(info)
            if filepath and Path(filepath).exists():
                self.finished.emit(str(filepath))
            else:
                self.error.emit("Файл не найден после загрузки")
        except Exception as e:
            self.error.emit(str(e)[:300])


class VoiceThread(QThread):
    """Push-to-talk: записывает N секунд и транскрибирует через Whisper tiny."""
    recognized = pyqtSignal(str)

    def __init__(self, duration:float=5.0):
        super().__init__()
        self.duration = duration

    def run(self):
        if not AUDIO_OK:
            self.recognized.emit("❌ sounddevice не установлен"); return
        try:
            self.recognized.emit("⏺ Идёт запись…")
            audio = sd.rec(int(self.duration*16000),samplerate=16000,channels=1,dtype="float32")
            sd.wait()
            self.recognized.emit("🤔 Распознаём…")
            try:
                import whisper
                model = whisper.load_model("tiny")
                result = model.transcribe(audio.ravel(), language="ru", fp16=False)
                self.recognized.emit(result["text"].strip())
            except ImportError:
                from faster_whisper import WhisperModel
                model = WhisperModel("tiny", device="cpu", compute_type="int8")
                segs, _ = model.transcribe(audio.ravel(), language="ru")
                self.recognized.emit(" ".join(s.text.strip() for s in segs).strip())
        except Exception as e:
            self.recognized.emit(f"❌ {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  DIALOGS
# ══════════════════════════════════════════════════════════════════════════════
class LyricsConfirmDialog(QDialog):
    """Показывает несколько вариантов текста, пользователь выбирает нужный."""
    def __init__(self, candidates:list[dict], artist:str, title:str, parent=None):
        super().__init__(parent)
        self.candidates = candidates
        self.selected   = candidates[0] if candidates else None
        self.setWindowTitle(f"📝 Текст: {artist} — {title}")
        self.setMinimumSize(750, 520)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lbl = QLabel("Найдены варианты текста. Выбери нужный или нажми «Без текста»:")
        lbl.setStyleSheet("color:#ffdc28; font-size:14px;")
        lay.addWidget(lbl)

        spl = QSplitter(Qt.Orientation.Horizontal)

        # Левая — список
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(0,0,0,0)
        ll.addWidget(QLabel("Варианты:"))
        self.lst = QListWidget()
        for c in self.candidates:
            icon = "⚡" if c["synced"] else "📝"
            self.lst.addItem(f"{icon} [{c['source']}] {c['artist']} — {c['title']}")
        if self.candidates: self.lst.setCurrentRow(0)
        self.lst.currentRowChanged.connect(self._preview)
        ll.addWidget(self.lst)
        skip = QPushButton("🔇 Без текста (только STT)")
        skip.clicked.connect(self._skip)
        ll.addWidget(skip)
        spl.addWidget(left)

        # Правая — превью
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0,0,0,0)
        rl.addWidget(QLabel("Превью текста:"))
        self.preview = QTextEdit(); self.preview.setReadOnly(True)
        rl.addWidget(self.preview)
        spl.addWidget(right)
        spl.setSizes([300, 450])
        lay.addWidget(spl)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._ok)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)
        if self.candidates: self._preview(0)

    def _preview(self, row:int):
        if 0 <= row < len(self.candidates):
            self.preview.setText(self.candidates[row]["preview"])

    def _ok(self):
        r = self.lst.currentRow()
        self.selected = self.candidates[r] if 0 <= r < len(self.candidates) else None
        self.accept()

    def _skip(self):
        self.selected = None; self.accept()


class ProcessingDialog(QDialog):
    """Запускает ProcessingThread, показывает прогресс, кнопку Отмена."""
    def __init__(self, item:dict, settings:dict, parent=None):
        super().__init__(parent)
        self.result_data = None
        self._thread = ProcessingThread(item, settings)
        self._thread.progress.connect(self._prog)
        self._thread.finished.connect(self._done)
        self._thread.error.connect(self._err)
        self.setWindowTitle(f"⚙️  {item.get('title','Обработка…')}")
        self.setModal(True); self.setMinimumSize(500, 220)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        self.title_lbl = QLabel("Готовим трек для карaоке…")
        self.title_lbl.setStyleSheet("font-size:15px; color:#ffdc28; font-weight:bold;")
        lay.addWidget(self.title_lbl)

        self.status_lbl = QLabel("Инициализация…"); self.status_lbl.setWordWrap(True)
        lay.addWidget(self.status_lbl)

        self.bar = QProgressBar(); self.bar.setRange(0,0)
        lay.addWidget(self.bar)

        if BACKEND_OK:
            g = bk.gpu()
            lay.addWidget(QLabel(g.info()))

        cancel = QPushButton("❌  Отмена")
        cancel.clicked.connect(self._cancel)
        lay.addWidget(cancel)

    def showEvent(self, e):
        super().showEvent(e); self._thread.start()

    def _prog(self, msg): self.status_lbl.setText(msg)

    def _done(self, data:dict):
        self.result_data = data; self.accept()

    def _err(self, err):
        QMessageBox.critical(self,"Ошибка обработки", err[:600])
        self.reject()

    def _cancel(self):
        self._thread.cancel(); self._thread.quit(); self.reject()


class DownloadDialog(QDialog):
    """
    Диалог скачивания: сначала ищет 8 вариантов на YT, показывает
    список (название, канал, длительность), потом скачивает выбранный.
    """
    track_ready = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⬇️  Найти и скачать трек")
        self.setMinimumSize(680, 480)
        self._out      = str(DOWNLOADS_DIR)
        self._results  = []
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)

        # Search bar
        top = QHBoxLayout()
        self.inp = QLineEdit()
        self.inp.setPlaceholderText("Платина — Санта Клаус  /  PHARAOH Дико, например…")
        self.inp.returnPressed.connect(self._search)
        top.addWidget(self.inp)
        self.search_btn = QPushButton("🔍 Найти")
        self.search_btn.setFixedWidth(90)
        self.search_btn.clicked.connect(self._search)
        top.addWidget(self.search_btn)
        lay.addLayout(top)

        # Status + bar
        self.status = QLabel("Введи запрос и нажми «Найти»")
        self.status.setStyleSheet("color:#888; font-size:12px;")
        lay.addWidget(self.status)
        self.bar = QProgressBar(); self.bar.setRange(0,0); self.bar.hide()
        lay.addWidget(self.bar)

        # Results list
        lbl = QLabel("Результаты (выбери нужный вариант):")
        lay.addWidget(lbl)
        self.lst = QListWidget()
        self.lst.setAlternatingRowColors(True)
        self.lst.setStyleSheet(
            "QListWidget { alternate-background-color: #12122a; }"
            "QListWidget::item { padding: 6px 10px; border-bottom: 1px solid #1e1e38; }"
        )
        self.lst.itemDoubleClicked.connect(self._download_selected)
        lay.addWidget(self.lst)

        # Buttons
        row = QHBoxLayout()
        self.dl_btn = QPushButton("⬇️  Скачать выбранный")
        self.dl_btn.setEnabled(False)
        self.dl_btn.clicked.connect(self._download_selected)
        cl = QPushButton("Закрыть")
        cl.clicked.connect(self.close)
        row.addWidget(self.dl_btn); row.addWidget(cl)
        lay.addLayout(row)

    def _search(self):
        q = self.inp.text().strip()
        if not q: return
        self.lst.clear(); self._results = []
        self.dl_btn.setEnabled(False)
        self.bar.show()
        self.status.setText(f"🔍 Ищем «{q}» на YouTube…")
        self._st = SearchThread(q)
        self._st.results.connect(self._on_results)
        self._st.error.connect(lambda e: (self.bar.hide(), self.status.setText(f"❌ {e[:200]}")))
        self._st.start()

    def _on_results(self, items: list):
        self.bar.hide()
        self._results = items
        self.lst.clear()
        if not items:
            self.status.setText("Ничего не найдено, попробуй другой запрос")
            return
        self.status.setText(f"Найдено вариантов: {len(items)}. Двойной клик или «Скачать».")
        for it in items:
            views = f"{it['views']//1000}K" if it['views'] > 1000 else str(it['views'])
            self.lst.addItem(
                f"🎵  {it['title']}\n"
                f"    📺 {it['channel']}  ⏱ {it['duration']}  👁 {views}"
            )
        self.lst.setCurrentRow(0)
        self.dl_btn.setEnabled(True)

    def _download_selected(self):
        row = self.lst.currentRow()
        if row < 0 or row >= len(self._results): return
        it = self._results[row]
        self.dl_btn.setEnabled(False)
        self.search_btn.setEnabled(False)
        self.bar.show()
        self.status.setText(f"⬇️ Скачиваем: {it['title'][:60]}…")
        self._dt = DownloadThread(it["url"], self._out, is_url=True)
        self._dt.progress.connect(self.status.setText)
        self._dt.finished.connect(self._on_done)
        self._dt.error.connect(lambda e: (
            self.bar.hide(),
            self.status.setText(f"❌ {e[:200]}"),
            self.dl_btn.setEnabled(True),
            self.search_btn.setEnabled(True),
        ))
        self._dt.start()

    def _on_done(self, path: str):
        self.bar.hide()
        self.status.setText(f"✅ Скачано: {Path(path).name}")
        self.dl_btn.setEnabled(True)
        self.search_btn.setEnabled(True)
        self.track_ready.emit(path)


class RenderThread(QThread):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, data: dict, wpl: int, out_path: Path):
        super().__init__()
        self.data = data
        self.wpl = wpl
        self.out_path = out_path

    def run(self):
        try:
            lines = [self.data["words"][i:i+self.wpl] for i in range(0, len(self.data["words"]), self.wpl)]
            duration = self.data["words"][-1]["end"] + 1.0 if self.data["words"] else 0
            # Вызываем функцию рендера из бэкенда
            bk.build_video(lines, Path(self.data["instrumental"]), self.out_path, duration)
            self.finished.emit(str(self.out_path))
        except Exception as e:
            import traceback
            self.error.emit(f"{e}\n{traceback.format_exc()[-600:]}")


class RenderDialog(QDialog):
    def __init__(self, data: dict, wpl: int, out_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🎬 Сохранение видео")
        self.setModal(True)
        self.setMinimumSize(400, 150)
        self.out_path = out_path

        lay = QVBoxLayout(self)
        self.lbl = QLabel(f"Рендерим MP4 файл...\n{out_path.name}")
        self.lbl.setStyleSheet("font-size:14px; color:#ffdc28;")
        lay.addWidget(self.lbl)

        self.bar = QProgressBar()
        self.bar.setRange(0, 0) # Бесконечная анимация загрузки
        lay.addWidget(self.bar)

        self._thread = RenderThread(data, wpl, out_path)
        self._thread.finished.connect(self.accept)
        self._thread.error.connect(self._err)

    def showEvent(self, e):
        super().showEvent(e)
        self._thread.start()

    def _err(self, err):
        QMessageBox.critical(self, "Ошибка рендера", err)
        self.reject()


# ══════════════════════════════════════════════════════════════════════════════
#  КАЛИБРОВКА И НАСТРОЙКА КНОПОК HAUTE42
# ══════════════════════════════════════════════════════════════════════════════
class Haute42CalibrationDialog(QDialog):
    """Выбор пресета или ручная калибровка 4 кнопок (LEFT, DOWN, UP, RIGHT) на Haute42."""

    def __init__(self, ctrl: Haute42Controller, parent=None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.setWindowTitle("🎮 Настройка кнопок Haute42 T13")
        self.setMinimumSize(500, 340)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        lbl = QLabel(
            "Выбери готовую раскладку или нажми «Калибровать вручную»,\n"
            "чтобы задать любые 4 кнопки (◀ Влево, ▼ Вниз, ▲ Вверх, ▶ Вправо) для ритма."
        )
        lbl.setWordWrap(True)
        lay.addWidget(lbl)

        self.cur_lbl = QLabel()
        self.cur_lbl.setStyleSheet("font-size:14px; font-weight:bold; color:#2df08a; padding:6px; background:#10172f; border-radius:6px;")
        lay.addWidget(self.cur_lbl)
        self._refresh_label()

        presets = GAMEPAD_PRESETS if self.ctrl.backend == "gamepad" else PRESETS
        pres_grp = QGroupBox("Готовые пресеты (стоковый GP2040-CE)" if self.ctrl.backend == "gamepad" else "Готовые пресеты")
        pl = QVBoxLayout(pres_grp)
        for key, info in presets.items():
            btn = QPushButton(info["label"])
            btn.clicked.connect(lambda _=False, l=info["lanes"]: self._apply_preset(l))
            pl.addWidget(btn)
        lay.addWidget(pres_grp)

        row = QHBoxLayout()
        self.cal_btn = QPushButton("🎯 Калибровать 4 кнопки")
        self.cal_btn.setEnabled(self.ctrl.connected)
        self.cal_btn.clicked.connect(self._run_manual)
        row.addWidget(self.cal_btn)

        self.od_btn = QPushButton("★ 5-я (Овердрайв)")
        self.od_btn.setEnabled(self.ctrl.connected)
        self.od_btn.clicked.connect(self._run_od_cal)
        row.addWidget(self.od_btn)

        close_btn = QPushButton("Готово")
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)

    def _refresh_label(self):
        b = [self.ctrl.format_button(x) for x in self.ctrl.lane_buttons]
        od = self.ctrl.format_button(self.ctrl.overdrive_button)
        mode_tag = "GP2040/Gamepad" if self.ctrl.backend == "gamepad" else "Serial RGB"
        self.cur_lbl.setText(
            f"[{mode_tag}]  ◀ {b[0]}   ▼ {b[1]}   ▲ {b[2]}   ▶ {b[3]}   |   ★ OD: {od}"
        )

    def _run_od_cal(self):
        if not self.ctrl.connected:
            QMessageBox.warning(self, "Нет Haute42", "Сначала подключи контроллер Haute42 по USB!")
            return
        self.cur_lbl.setText("Нажми 5-ю кнопку (Овердрайв / Star Power) на Haute42…")
        QApplication.processEvents()
        self.ctrl.set_oled_now("OVERDRIVE BTN", "ZHMI 5-YU KNOPKU", "Star Power x2")
        btn = self.ctrl.wait_any_button(timeout_s=12.0)
        if btn is None:
            QMessageBox.warning(self, "Таймаут", "Кнопка не нажата за 12 секунд.")
            self._refresh_label()
            return
        if btn in self.ctrl.lane_buttons:
            QMessageBox.warning(self, "Конфликт", f"Кнопка #{btn} уже занята стрелкой ритма!")
            self._refresh_label()
            return
        self.ctrl.set_lane_mapping(self.ctrl.lane_buttons, overdrive_btn=btn)
        self.ctrl.set_oled_now("OD GOTOVO!", f"Knopka #{btn}", "S NOVYM GODOM!")
        self._refresh_label()

    def _apply_preset(self, lanes: list[int]):
        self.ctrl.set_lane_mapping(lanes)
        self._refresh_label()

    def _run_manual(self):
        if not self.ctrl.connected:
            QMessageBox.warning(self, "Нет Haute42", "Сначала подключи контроллер Haute42 по USB!")
            return
        prompts = [
            ("ВЛЕВО (◀)", "ZHMI: <- VLEVO"),
            ("ВНИЗ (▼)", "ZHMI: v VNIZ"),
            ("ВВЕРХ (▲)", "ZHMI: ^ VVERH"),
            ("ВПРАВО (▶)", "ZHMI: -> VPRAVO"),
        ]
        chosen: list[int] = []
        for idx, (ru_name, oled_txt) in enumerate(prompts):
            self.cur_lbl.setText(f"Шаг {idx+1}/4: Нажми кнопку {ru_name} на Haute42…")
            QApplication.processEvents()
            self.ctrl.set_oled_now("KALIBROVKA", oled_txt, f"Shag {idx+1}/4")
            btn = self.ctrl.wait_any_button(timeout_s=12.0)
            if btn is None:
                QMessageBox.warning(self, "Таймаут", "Кнопка не нажата за 12 секунд — калибровка отменена.")
                self._refresh_label()
                return
            if btn in chosen:
                QMessageBox.warning(self, "Повтор", f"Кнопка #{btn} уже выбрана! Начни калибровку заново.")
                self._refresh_label()
                return
            chosen.append(btn)

        self.ctrl.set_lane_mapping(chosen)
        self.ctrl.set_oled_now("GOTOVO!", f"{chosen}", "S NOVYM GODOM!")
        self._refresh_label()


class FestiveTracksDialog(QDialog):
    """Быстрое добавление треков с компьютера (включая новогодние и уже скачанные)."""

    selected_paths = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🎄 Треки на компьютере (Новогодний сборник)")
        self.setMinimumSize(620, 440)
        self._found: list[tuple[Path, str, str]] = []
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Выбери треки из папок Караоке и Музыка (двойной клик или кнопка добавить):"))
        self.lst = QListWidget()
        self.lst.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        lay.addWidget(self.lst)

        search_dirs = [
            Path.home() / "Karaoke" / "Downloads",
            Path.home() / "Downloads" / "rap_karaoke",
            Path.home() / "Music",
        ]
        seen = set()
        candidates: list[Path] = []
        for d in search_dirs:
            if d.exists():
                for ext in ("*.mp3", "*.wav", "*.flac", "*.m4a"):
                    for p in d.glob(ext):
                        rp = str(p.resolve())
                        if rp not in seen:
                            seen.add(rp)
                            candidates.append(p)
        # Добавляем Санта Клауса если есть в альбоме Платины
        santa = Path.home() / "Music" / "Платина (притистрит)" / "Альбомы" / "(2019) Опиаты Круг" / "08. Санта Клаус.mp3"
        if santa.exists() and str(santa.resolve()) not in seen:
            candidates.insert(0, santa)

        for p in sorted(candidates, key=lambda x: ("санта" not in x.name.lower() and "xmas" not in x.name.lower(), x.name.lower())):
            a, t = bk.guess_meta(p.name) if BACKEND_OK else ("", p.stem)
            if "Санта Клаус" in p.name and not a:
                a, t = "Платина", "Санта Клаус"
            h = bk.get_file_hash(p) if BACKEND_OK else ""
            cached = "⚡" if (h and (APP_DIR / f"{h}_vocals.wav").exists() and (APP_DIR / f"{h}_timings.json").exists()) else "🎵"
            self._found.append((p, a, t))
            self.lst.addItem(f"{cached}  {a + ' — ' if a else ''}{t}   ({p.parent.name})")

        row = QHBoxLayout()
        add_btn = QPushButton("➕ Добавить выбранные в очередь")
        add_btn.clicked.connect(self._add_sel)
        add_all = QPushButton("🎄 Добавить все видимые")
        add_all.clicked.connect(self._add_all)
        cl = QPushButton("Закрыть")
        cl.clicked.connect(self.close)
        row.addWidget(add_btn)
        row.addWidget(add_all)
        row.addWidget(cl)
        lay.addLayout(row)

    def _add_sel(self):
        rows = [idx.row() for idx in self.lst.selectedIndexes()]
        if not rows:
            return
        self.selected_paths.emit([self._found[r] for r in sorted(set(rows))])
        self.accept()

    def _add_all(self):
        if self._found:
            self.selected_paths.emit(self._found)
            self.accept()


_RZA_ROLE_CHOICES = [
    ("kick", "● Кик / 808"),
    ("snare", "✖ Снейр / Клэп"),
    ("cowbell", "◈ Коубелл / Перк"),
    ("hat", "✦ Хэт / Тарелка"),
    ("synth", "▲ Синт / Пердёж"),
]


class RzaSoundPickerDialog(QDialog):
    """Окно прослушивания и выбора всратых звуков RZA галочками + назначение роли по биту."""

    def __init__(self, bank: RzaSoundBank, parent=None):
        super().__init__(parent)
        self.bank = bank
        self.entries = bank.load_catalog()
        self._row_widgets: list[dict] = []
        self.setWindowTitle("🎛 Выбор всратых звуков RZA")
        self.setMinimumSize(760, 560)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        hdr = QLabel(
            "Нажми ▶ рядом со звуком чтобы послушать, поставь галочки ☑ на нужных и выбери роль на бите:"
        )
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color: #ffd93d; font-size: 13px; font-weight: bold;")
        lay.addWidget(hdr)

        # Верхняя панель фильтров и массового выбора
        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        self.only_220_cb = QCheckBox("Только 2:20+")
        self.only_220_cb.setChecked(False)
        self.only_220_cb.toggled.connect(self._apply_filter)
        ctrl.addWidget(self.only_220_cb)

        def B(txt, fn, tip=""):
            b = QPushButton(txt)
            if tip:
                b.setToolTip(tip)
            b.clicked.connect(fn)
            return b

        ctrl.addStretch()
        ctrl.addWidget(B("★ Набор 2:20", self._select_only_220, "Отметить галочками сэмплы из финала с 2:20"))
        ctrl.addWidget(B("☑ Все", lambda: self._set_all(True)))
        ctrl.addWidget(B("☐ Снять", lambda: self._set_all(False)))
        ctrl.addWidget(B("✦ Тест", self._play_random_checked, "Случайный из отмеченных"))
        ctrl.addWidget(B("✚ Свой WAV", self._add_custom_wav))
        lay.addLayout(ctrl)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { background: #101526; border: 1px solid #2b355c; border-radius: 8px; }")
        self.rows_host = QWidget()
        self.rows_lay = QVBoxLayout(self.rows_host)
        self.rows_lay.setContentsMargins(8, 8, 8, 8)
        self.rows_lay.setSpacing(5)
        self.scroll.setWidget(self.rows_host)
        lay.addWidget(self.scroll, stretch=1)

        self._rebuild_rows()

        bot = QHBoxLayout()
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #4ce8ff; font-size: 12px;")
        bot.addWidget(self.status_lbl, stretch=1)

        save_btn = QPushButton("✔ Сохранить и применить")
        save_btn.setStyleSheet(
            "QPushButton { background: #2df08a; color: #081218; font-weight: bold; padding: 7px 18px; border-radius: 6px; }"
            "QPushButton:hover { background: #ffd93d; }"
        )
        save_btn.clicked.connect(self._save_and_close)
        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)
        bot.addWidget(cancel_btn)
        bot.addWidget(save_btn)
        lay.addLayout(bot)
        self._update_count()

    def _rebuild_rows(self):
        while self.rows_lay.count():
            it = self.rows_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self._row_widgets.clear()

        for entry in self.entries:
            row_w = QWidget()
            row_w.setStyleSheet("QWidget { background: #171e36; border-radius: 6px; }")
            hl = QHBoxLayout(row_w)
            hl.setContentsMargins(8, 5, 8, 5)
            hl.setSpacing(8)

            cb = QCheckBox()
            cb.setChecked(bool(entry.get("enabled", True)))
            cb.toggled.connect(lambda _c: self._update_count())
            hl.addWidget(cb)

            play_b = QPushButton("▶")
            play_b.setFixedSize(34, 28)
            play_b.setToolTip("Послушать этот звук")
            fn = entry["file"]
            lbl_txt = entry["label"]
            play_b.clicked.connect(lambda _chk=False, f=fn, t=lbl_txt: self._play_file(f, t))
            hl.addWidget(play_b)

            grp = entry.get("group", "2:20")
            badge = "[2:20]" if grp == "2:20" else ("[свой]" if grp == "custom" else "[ранн]")
            badge_col = "#ffd93d" if grp == "2:20" else ("#4ce8ff" if grp == "custom" else "#8894ba")
            grp_lbl = QLabel(badge)
            grp_lbl.setFixedWidth(54)
            grp_lbl.setStyleSheet(f"color: {badge_col}; font-size: 11px; font-weight: bold;")
            hl.addWidget(grp_lbl)

            name_lbl = QLabel(f"{entry['label']}  ({entry.get('dur', 0.3):.2f}с)")
            name_lbl.setStyleSheet("color: #eaf0ff; font-size: 12px;")
            hl.addWidget(name_lbl, stretch=1)

            role_cb = QComboBox()
            role_cb.setFixedWidth(165)
            cur_role = entry.get("role", "synth")
            sel_i = 0
            for idx_r, (rk_id, rk_lbl) in enumerate(_RZA_ROLE_CHOICES):
                role_cb.addItem(rk_lbl, rk_id)
                if rk_id == cur_role:
                    sel_i = idx_r
            role_cb.setCurrentIndex(sel_i)
            hl.addWidget(role_cb)

            self.rows_lay.addWidget(row_w)
            self._row_widgets.append({"entry": entry, "widget": row_w, "cb": cb, "role_cb": role_cb})

        self.rows_lay.addStretch()
        self._apply_filter()

    def _apply_filter(self):
        only_220 = self.only_220_cb.isChecked()
        for rw in self._row_widgets:
            vis = (not only_220) or (rw["entry"].get("group") in ("2:20", "custom"))
            rw["widget"].setVisible(vis)

    def _set_all(self, val: bool):
        for rw in self._row_widgets:
            if rw["widget"].isVisible():
                rw["cb"].setChecked(val)
        self._update_count()

    def _select_only_220(self):
        for rw in self._row_widgets:
            rw["cb"].setChecked(rw["entry"].get("group") == "2:20")
        self._update_count()

    def _update_count(self):
        cnt = sum(1 for rw in self._row_widgets if rw["cb"].isChecked())
        self.status_lbl.setText(f"Выбрано звуков: {cnt} / {len(self._row_widgets)}")

    def _play_file(self, filename: str, label: str):
        if not AUDIO_OK:
            self.status_lbl.setText("⚠️ Аудио отключено (нет sounddevice)")
            return
        buf = self.bank.load_sample_buf(filename)
        if buf is None:
            return
        sd.stop()
        sd.play(np.clip(buf, -1.0, 1.0), self.bank.sr)
        self.status_lbl.setText(f"▶ Играет: {label}")

    def _play_random_checked(self):
        checked = [rw for rw in self._row_widgets if rw["cb"].isChecked()]
        if not checked:
            self.status_lbl.setText("Отметь хотя бы один звук галочкой!")
            return
        pick = checked[int(np.random.integers(0, len(checked)))]
        self._play_file(pick["entry"]["file"], pick["entry"]["label"])

    def _add_custom_wav(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Добавить свой WAV звук RZA", str(Path.home()), "Аудио (*.wav *.mp3 *.ogg *.flac)"
        )
        if not path:
            return
        src = Path(path)
        sdir = Path(__file__).resolve().parent / "rza_samples"
        sdir.mkdir(parents=True, exist_ok=True)
        out_name = f"synth_custom_{re.sub(r'[^a-zA-Z0-9_-]+', '_', src.stem)}.wav"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", "1.4", "-ar", "44100", "-ac", "2", str(sdir / out_name)],
                check=True,
            )
            dur = round(float(sf.info(str(sdir / out_name)).duration), 3)
            self.entries.append({
                "file": out_name,
                "role": "synth",
                "label": f"Свой: {src.stem[:26]}",
                "dur": dur,
                "group": "custom",
                "enabled": True,
                "heavy": True,
            })
            self._rebuild_rows()
            self._update_count()
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось импортировать звук:\n{e}")

    def _save_and_close(self):
        out_entries: list[dict] = []
        for rw in self._row_widgets:
            e = dict(rw["entry"])
            e["enabled"] = bool(rw["cb"].isChecked())
            role_id = rw["role_cb"].currentData() or e.get("role", "synth")
            e["role"] = role_id
            out_entries.append(e)
        self.bank.save_catalog(out_entries)
        self.accept()


class ColabPackThread(QThread):
    """В фоне собирает треки очереди в 1 zip (с конвертацией .webm->.mp3 по MD5) для Colab T4 GPU."""

    status = pyqtSignal(str)
    done = pyqtSignal(str, int)
    failed = pyqtSignal(str)

    def __init__(self, items: list[dict], cache_dir: Path, diff_key: str = "normal"):
        super().__init__()
        self.items = list(items)
        self.cache_dir = Path(cache_dir)
        self.diff_key = diff_key

    def run(self):
        try:
            out_zip, cnt = mapperatorinator_runner.export_colab_pack(
                self.items,
                self.cache_dir,
                diff_key=self.diff_key,
                status_cb=self.status.emit,
                only_missing=True,
            )
            self.done.emit(str(out_zip), int(cnt))
        except Exception as e:
            self.failed.emit(str(e))


# ══════════════════════════════════════════════════════════════════════════════
#  PANELS
# ══════════════════════════════════════════════════════════════════════════════
class QueuePanel(QWidget):
    play_req = pyqtSignal(int)
    export_mp4_req = pyqtSignal(int)
    upgrade_ai_req = pyqtSignal()
    colab_osu_req = pyqtSignal()
    quick_dl_req = pyqtSignal(str)
    tracks_added = pyqtSignal()

    _AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus", ".webm"}

    def __init__(self, q: TrackQueue):
        super().__init__()
        self.q = q
        self._pending_downloads: dict[int, dict] = {}
        self.setAcceptDrops(True)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        hdr = QLabel("≡  Очередь треков  (Drag & Drop файлов или папок)")
        hdr.setStyleSheet("font-size:15px; font-weight:bold; color:#ffd93d; padding:2px 0;")
        lay.addWidget(hdr)

        # Быстрая строка YouTube прямо над очередью (без модального окна!)
        qyt_row = QHBoxLayout()
        qyt_row.setSpacing(6)
        self.quick_yt = QLineEdit()
        self.quick_yt.setPlaceholderText("Вставь ссылку YouTube или напиши трек (например: Платина Санта Клаус) → Enter")
        self.quick_yt.returnPressed.connect(self._emit_quick_dl)
        qyt_row.addWidget(self.quick_yt, stretch=1)
        self.quick_btn = QPushButton("↓ В очередь")
        self.quick_btn.setToolTip("Скачать в фоне (bestaudio без пересжатия) прямо в очередь")
        self.quick_btn.clicked.connect(self._emit_quick_dl)
        qyt_row.addWidget(self.quick_btn)
        lay.addLayout(qyt_row)

        self.lst = QListWidget()
        self.lst.setAcceptDrops(False)
        self.lst.currentRowChanged.connect(self._on_row_selected)
        self.lst.itemClicked.connect(lambda i: self._on_row_selected(self.lst.row(i)))
        self.lst.itemDoubleClicked.connect(lambda i: self.play_req.emit(self.lst.row(i)))
        lay.addWidget(self.lst)

        row = QHBoxLayout()
        def B(t, fn, tip=""):
            b = QPushButton(t)
            if tip:
                b.setToolTip(tip)
            b.clicked.connect(fn)
            return b
        row.addWidget(B("+ Файл", self._add_file))
        row.addWidget(B("❄ Сборник ПК", self._add_local_pack))
        row.addWidget(B("↓ YT", self._download))
        row.addWidget(B("▲", self._up))
        row.addWidget(B("▼", self._down))
        row.addWidget(B("✕", self._remove))
        self.ai_btn = B(
            "★ Прокачать AI",
            self.upgrade_ai_req.emit,
            "В фоне прогнать очередь через студийный UVR AI (+ Mapperatorinator .osu 4K, если установлено .venv_mapper)",
        )
        row.addWidget(self.ai_btn)
        self.colab_btn = B(
            "🎯 .OSU Colab",
            self.colab_osu_req.emit,
            "Собрать треки без .osu в 1 zip, открыть Google Colab (T4 GPU) и автоматически подхватить скачанный zip с картами!",
        )
        row.addWidget(self.colab_btn)
        row.addWidget(B("MP4", self._export_mp4))
        row.addWidget(B("↻ Текст", self._resync_lyrics, "Сбросить тайминги текста и выбрать/снять заново через Whisper"))
        row.addWidget(B("Кэш", self._clear_cache))
        lay.addLayout(row)
        self.refresh()

    def _emit_quick_dl(self):
        txt = self.quick_yt.text().strip()
        if not txt:
            return
        self.quick_yt.clear()
        self.quick_dl_req.emit(txt)

    def set_download_progress(self, job_id: int, pct: int, label: str):
        self._pending_downloads[job_id] = {"pct": int(pct), "label": label}
        self.refresh()

    def remove_download_job(self, job_id: int):
        if self._pending_downloads.pop(job_id, None) is not None:
            self.refresh()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        added = 0
        imported_osu = 0
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() == ".osu":
                if 0 <= self.q.current < len(self.q.items):
                    item = self.q.items[self.q.current]
                    h = item.get("hash") or (bk.get_file_hash(Path(item["path"])) if BACKEND_OK and item.get("path") else "")
                    if h:
                        notes = load_osu_4k_notes(p, diff_key="chaos")
                        if notes:
                            shutil.copy2(p, APP_DIR / f"{h}_osu.osu")
                            imported_osu += 1
                            QMessageBox.information(
                                self,
                                "Карта .osu 4K импортирована",
                                f"Для «{item.get('title', '')}» подключена карта:\n{p.name}\n\n"
                                f"Нот: {len(notes)} (холдов: {sum(1 for n in notes if n.duration > 0)}).",
                            )
                        else:
                            QMessageBox.warning(self, "Не подошла карта", f"В {p.name} не найдено нот osu!mania 4K (Mode: 3).")
                else:
                    QMessageBox.information(self, "Выдели трек", "Сначала выдели трек в очереди, затем перетащи на него .osu карту.")
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in self._AUDIO_EXTS:
                        a, t = self._parse_filename(str(child))
                        if self.q.add_unique(str(child), a, t):
                            added += 1
            elif p.is_file() and p.suffix.lower() in self._AUDIO_EXTS:
                a, t = self._parse_filename(str(p))
                if self.q.add_unique(str(p), a, t):
                    added += 1
        if added > 0 or imported_osu > 0:
            self.refresh()
        if added > 0:
            self.tracks_added.emit()
        e.acceptProposedAction()

    def _format_item(self, i: int, item: dict) -> str:
        tier_tags = {"ai": "[★ AI]    ", "fast": "[⚡ БЫСТРО]", "raw": "[♪ БЭК]   "}
        cur = "▶" if i == self.q.current else " "
        tier = self.q.stem_tier(item)
        proc = tier_tags.get(tier, "[НОВЫЙ]   ")
        h = item.get("hash", "")
        osu_badge = "  [🎯 .OSU]" if (h and find_osu_4k_chart(APP_DIR, h) is not None) else ""
        return f"{cur} {proc}  {item.get('artist', '')} — {item.get('title', '')}{osu_badge}"

    def _on_row_selected(self, row: int):
        if row < 0 or row >= len(self.q.items):
            return
        if self.q.current != row:
            self.q.current = row
            self.q.save()
        for i, item in enumerate(self.q.items):
            w_item = self.lst.item(i)
            if w_item is not None:
                txt = self._format_item(i, item)
                if w_item.text() != txt:
                    w_item.setText(txt)

    def refresh(self):
        self.lst.blockSignals(True)
        try:
            self.lst.clear()
            for i, item in enumerate(self.q.items):
                self.lst.addItem(self._format_item(i, item))
            for _jid, info in self._pending_downloads.items():
                self.lst.addItem(f"  [⬇ {info['pct']:>3}%]  {info['label']}")
            if 0 <= self.q.current < len(self.q.items):
                self.lst.setCurrentRow(self.q.current)
        finally:
            self.lst.blockSignals(False)

    def _add_file(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Добавить треки", str(Path.home() / "Music"),
            "Аудио (*.mp3 *.wav *.flac *.ogg *.m4a *.opus *.webm)")
        added = False
        for p in paths:
            artist, title = self._parse_filename(p)
            if self.q.add_unique(p, artist, title):
                added = True
        self.refresh()
        if added:
            self.tracks_added.emit()

    def _add_local_pack(self):
        dlg = FestiveTracksDialog(self)
        dlg.setStyleSheet(DARK_STYLE)
        dlg.selected_paths.connect(self._on_pack_selected)
        dlg.exec()

    def _on_pack_selected(self, entries: list):
        added = False
        for p, a, t in entries:
            if self.q.add_unique(str(p), a, t):
                added = True
        self.refresh()
        if added:
            self.tracks_added.emit()

    def _export_mp4(self):
        r = self.lst.currentRow()
        if 0 <= r < len(self.q.items):
            self.export_mp4_req.emit(r)

    def _download(self):
        dlg = DownloadDialog(self)
        dlg.setStyleSheet(DARK_STYLE)
        dlg.track_ready.connect(self._on_dl)
        dlg.exec()

    def _on_dl(self, path: str):
        artist, title = self._parse_filename(path)
        self.q.add_unique(path, artist, title)
        self.refresh()
        self.tracks_added.emit()

    def _parse_filename(self, filename: str) -> tuple[str, str]:
        if BACKEND_OK:
            return bk.guess_meta(Path(filename).name)
        stem = Path(filename).stem
        for sep in (" - ", " — ", " – "):
            if sep in stem:
                a, t = stem.split(sep, 1)
                return a.strip(), t.strip()
        return "", stem

    def _up(self):
        r = self.lst.currentRow()
        if r > 0:
            self.q.move(r, -1)
            self.refresh()
            self.lst.setCurrentRow(r - 1)

    def _down(self):
        r = self.lst.currentRow()
        if r < len(self.q.items) - 1:
            self.q.move(r, 1)
            self.refresh()
            self.lst.setCurrentRow(r + 1)

    def _remove(self):
        r = self.lst.currentRow()
        if r >= 0:
            self.q.remove(r)
            self.refresh()

    def _resync_lyrics(self):
        r = self.lst.currentRow()
        if r < 0 or r >= len(self.q.items):
            QMessageBox.information(self, "Выбери трек", "Сначала выдели трек в списке.")
            return
        item = self.q.items[r]
        h = item.get("hash")
        if h:
            (APP_DIR / f"{h}_timings.json").unlink(missing_ok=True)
        item["force_whisper"] = True
        item["pick_lyrics"] = True
        self.q.save()
        QMessageBox.information(
            self,
            "Пересинхронизация текста",
            f"Тайминги для «{item.get('title', '')}» сброшены.\n"
            "При следующем запуске откроется выбор текста и пересчёт через Whisper.",
        )
        self.refresh()

    def _clear_cache(self):
        r = self.lst.currentRow()
        if r < 0 or r >= len(self.q.items):
            QMessageBox.information(self, "Мимо", "Сначала выдели трек в списке.")
            return

        item = self.q.items[r]
        h = item.get("hash")
        title = item.get("title", "Unknown")
        if not h:
            return

        reply = QMessageBox.question(
            self, "Очистка кэша",
            f"Сбросить кэш для трека:\n«{title}»?\n\n(Удалятся сохраненный минус, вокал, бит-чарт, .osu-карта и тайминги текста.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            deleted = 0
            for p in APP_DIR.glob(f"{h}_*"):
                try:
                    p.unlink()
                    deleted += 1
                except Exception as e:
                    print(f"Ошибка удаления {p}: {e}")
            if deleted > 0:
                QMessageBox.information(self, "Готово", f"Очищено кэш-файлов: {deleted}")
            else:
                QMessageBox.information(self, "Пусто", "Для этого трека кэш еще не создавался.")
            self.refresh()


class LeaderboardPanel(QWidget):
    def __init__(self, lb: Leaderboard):
        super().__init__()
        self.lb = lb
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        hdr = QLabel("🏆  Новогодний Лидерборд Дуэтов")
        hdr.setStyleSheet("font-size:16px; font-weight:bold; color:#ffd93d; padding:4px 0;")
        top.addWidget(hdr)
        top.addStretch()

        self.filter_cb = QComboBox()
        self.filter_cb.addItems(["Все заезды", "Только дуэты (GTA + Рэп)"])
        self.filter_cb.currentIndexChanged.connect(self.refresh)
        top.addWidget(self.filter_cb)
        lay.addLayout(top)

        self.lst = QListWidget()
        self.lst.setStyleSheet("font-family: 'DejaVu Sans Mono', monospace; font-size: 13px;")
        lay.addWidget(self.lst)

        row = QHBoxLayout()
        row.addWidget(self._btn("🔄 Обновить", self.refresh))
        row.addWidget(self._btn("🗑 Сбросить таблицу", self._clear_lb))
        lay.addLayout(row)
        self.refresh()

    def _btn(self, t, fn):
        b = QPushButton(t)
        b.clicked.connect(fn)
        return b

    def _clear_lb(self):
        if QMessageBox.question(self, "Сброс", "Очистить весь лидерборд?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.lb.clear()
            self.refresh()

    def refresh(self):
        self.lst.clear()
        medals = ["★ #1", "★ #2", "★ #3"]
        duo_only = self.filter_cb.currentIndex() == 1
        rows = self.lb.all_scores(duo_only=duo_only)
        if not rows:
            self.lst.addItem("   Пока пусто! Сыграйте первый новогодний раунд ❄")
            return
        for i, s in enumerate(rows[:60]):
            m = medals[i] if i < 3 else f"  #{i+1:<2}"
            total_s = s.get("team_score", s.get("score", 0))
            if s.get("duo_mode"):
                names = f"{s.get('p1_name', 'МС')} + {s.get('p2_name', 'Бит')}"
                detail = (
                    f"Рэп:{s.get('p1_score', 0):.0f} | "
                    f"Бит:{s.get('p2_accuracy', 0):.0f}% x{s.get('max_combo', 0)} | "
                    f"RZA:{s.get('rza_fails', 0)}"
                )
                self.lst.addItem(
                    f"{m} {names:<24} {total_s:>6} pts  [{detail}]  {s['track'][:24]}  ({s['date']})"
                )
            else:
                self.lst.addItem(
                    f"{m} {s.get('player', 'Player'):<24} {total_s:>6} pts  [Соло]  {s['track'][:24]}  ({s['date']})"
                )


class SettingsPanel(QWidget):
    def __init__(self, settings: Optional[dict] = None, haute42: Optional[Haute42Controller] = None):
        super().__init__()
        self.s = settings if settings is not None else load_settings()
        self.haute42 = haute42
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("⚙️  Настройки"))

        g1 = QGroupBox("Распознавание речи")
        g1l = QVBoxLayout(g1)
        self._row(g1l, "Whisper модель:", "model_cb",
                  ["tiny", "base", "small", "medium", "large", "large-v3"],
                  self.s.get("model", "medium"),
                  lambda t: self.s.update({"model": t}))
        self._row(g1l, "Язык:", "lang_cb", ["ru", "en", "auto"],
                  self.s.get("lang", "ru"),
                  lambda t: self.s.update({"lang": t}))
        lay.addWidget(g1)

        g2 = QGroupBox("Дисплей и Haute42")
        g2l = QVBoxLayout(g2)
        self._row(g2l, "Слов в строке:", "wpl_cb", ["4", "5", "6", "7", "8"],
                  str(self.s.get("words_per_line", 6)),
                  lambda t: self.s.update({"words_per_line": int(t)}))

        bl = QHBoxLayout()
        bl.addWidget(QLabel("☀ Яркость LED Haute42 (%):"))
        self.bright_sl = QSlider(Qt.Orientation.Horizontal)
        self.bright_sl.setRange(15, 100)
        self.bright_sl.setValue(int(self.s.get("haute42_brightness", 65)))
        self.bright_lbl = QLabel(f"{self.bright_sl.value()}%")
        self.bright_sl.valueChanged.connect(self._on_bright)
        bl.addWidget(self.bright_sl)
        bl.addWidget(self.bright_lbl)
        g2l.addLayout(bl)

        sl_spd = QHBoxLayout()
        sl_spd.addWidget(QLabel("Время пролёта стрелок (плавность):"))
        self.scroll_sl = QSlider(Qt.Orientation.Horizontal)
        self.scroll_sl.setRange(70, 160)
        self.scroll_sl.setValue(int(round(float(self.s.get("scroll_scale", 1.0)) * 100)))
        self.scroll_lbl = QLabel(f"{self.scroll_sl.value()}%")
        self.scroll_sl.valueChanged.connect(self._on_scroll_scale)
        sl_spd.addWidget(self.scroll_sl)
        sl_spd.addWidget(self.scroll_lbl)
        g2l.addLayout(sl_spd)

        sl_win = QHBoxLayout()
        sl_win.addWidget(QLabel("Окно попадания в бит (прощаемость):"))
        self.win_sl = QSlider(Qt.Orientation.Horizontal)
        self.win_sl.setRange(80, 160)
        self.win_sl.setValue(int(round(float(self.s.get("window_scale", 1.0)) * 100)))
        self.win_lbl = QLabel(f"{self.win_sl.value()}%")
        self.win_sl.valueChanged.connect(self._on_window_scale)
        sl_win.addWidget(self.win_sl)
        sl_win.addWidget(self.win_lbl)
        g2l.addLayout(sl_win)

        hw_modes = [("gh4", "Вертикаль • 4 верхних кнопки (GH)"), ("gta1", "Горизонталь • 1 полоса (GTA Lowrider)")]
        self._hw_mode_keys = [k for k, _ in hw_modes]
        hw_row = QHBoxLayout()
        hw_row.addWidget(QLabel("Режим дорожки:"))
        self.hw_mode_cb = QComboBox()
        for _, lbl in hw_modes:
            self.hw_mode_cb.addItem(lbl)
        cur_hm = self.s.get("highway_mode", "gh4")
        self.hw_mode_cb.setCurrentIndex(self._hw_mode_keys.index(cur_hm) if cur_hm in self._hw_mode_keys else 0)
        self.hw_mode_cb.currentIndexChanged.connect(lambda i: self.s.update({"highway_mode": self._hw_mode_keys[i]}))
        hw_row.addWidget(self.hw_mode_cb)
        g2l.addLayout(hw_row)

        sl_off = QHBoxLayout()
        sl_off.addWidget(QLabel("Калибровка бита (задержка колонок/BT):"))
        self.off_sl = QSlider(Qt.Orientation.Horizontal)
        self.off_sl.setRange(-150, 150)
        self.off_sl.setValue(int(self.s.get("audio_offset_ms", 0)))
        self.off_lbl = QLabel(f"{self.off_sl.value():+d} мс")
        self.off_sl.valueChanged.connect(self._on_audio_offset)
        sl_off.addWidget(self.off_sl)
        sl_off.addWidget(self.off_lbl)
        g2l.addLayout(sl_off)

        self.soft_spam_chk = QCheckBox("Мягкий спам (клик мимо не включает RZA, только −25 pts)")
        self.soft_spam_chk.setChecked(bool(self.s.get("soft_spam", False)))
        self.soft_spam_chk.toggled.connect(lambda v: self.s.update({"soft_spam": bool(v)}))
        g2l.addWidget(self.soft_spam_chk)

        self.sabotage_chk = QCheckBox("Баттл-саботаж (глитч текста караоке при 3+ промахах RZA)")
        self.sabotage_chk.setChecked(bool(self.s.get("battle_sabotage", True)))
        self.sabotage_chk.toggled.connect(lambda v: self.s.update({"battle_sabotage": bool(v)}))
        g2l.addWidget(self.sabotage_chk)

        self.auto_lyr_chk = QCheckBox("Автовыбор лучшего текста (без всплывающего окна)")
        self.auto_lyr_chk.setChecked(bool(self.s.get("auto_select_lyrics", True)))
        self.auto_lyr_chk.toggled.connect(lambda v: self.s.update({"auto_select_lyrics": bool(v)}))
        g2l.addWidget(self.auto_lyr_chk)

        lay.addWidget(g2)

        if BACKEND_OK:
            g4 = QGroupBox("Железо")
            g4l = QVBoxLayout(g4)
            g4l.addWidget(QLabel(bk.gpu().info()))
            lay.addWidget(g4)

        save_btn = QPushButton("💾  Сохранить настройки")
        save_btn.clicked.connect(lambda: save_settings(self.s))
        lay.addWidget(save_btn)
        lay.addStretch()

    def _on_bright(self, v: int):
        self.s["haute42_brightness"] = int(v)
        self.bright_lbl.setText(f"{v}%")
        if self.haute42 is not None:
            self.haute42.global_brightness = int(v)
            self.haute42._led_sent = [(-1, -1, -1, -1)] * self.haute42.NUM_LEDS

    def _on_scroll_scale(self, v: int):
        self.s["scroll_scale"] = round(v / 100.0, 2)
        self.scroll_lbl.setText(f"{v}%")

    def _on_window_scale(self, v: int):
        self.s["window_scale"] = round(v / 100.0, 2)
        self.win_lbl.setText(f"{v}%")

    def _on_audio_offset(self, v: int):
        self.s["audio_offset_ms"] = int(v)
        self.off_lbl.setText(f"{v:+d} мс")

    def _row(self, lay, label, attr, items, current, cb):
        hl = QHBoxLayout(); hl.addWidget(QLabel(label))
        cb_w = QComboBox(); cb_w.addItems(items); cb_w.setCurrentText(current)
        cb_w.currentTextChanged.connect(cb)
        setattr(self, attr, cb_w); hl.addWidget(cb_w); lay.addLayout(hl)


# ══════════════════════════════════════════════════════════════════════════════
#  VOICE COMMAND WIDGET
# ══════════════════════════════════════════════════════════════════════════════
class VoiceWidget(QWidget):
    command = pyqtSignal(str)

    def __init__(self):
        super().__init__(); self._t=None; self._build()

    def _build(self):
        lay = QHBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        self.btn = QPushButton("● Голос")
        self.btn.setFixedHeight(36)
        self.btn.setToolTip(
            "Нажми и скажи:\n"
            "«следующий трек [название]» — добавить/найти в очереди\n"
            "«напеть» — поёшь 5 сек, ищем по слуху\n"
            "«стоп» — пауза")
        self.btn.clicked.connect(self._record)
        self.lbl = QLabel("")
        self.lbl.setStyleSheet("color:#888; font-size:11px;")
        lay.addWidget(self.btn); lay.addWidget(self.lbl)

    def _record(self):
        self.btn.setEnabled(False)
        self.lbl.setText("⏺ Запись…")
        self._t = VoiceThread(5.0)
        self._t.recognized.connect(self._on_rec)
        self._t.finished.connect(lambda: self.btn.setEnabled(True))
        self._t.start()

    def _on_rec(self, text:str):
        self.lbl.setText(text[:60])
        if not any(text.startswith(c) for c in ("❌","⏺","🤔")):
            self.command.emit(text)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self, force_fast: bool = False):
        super().__init__()
        _seed_bundled_osu()
        self.setWindowTitle("🎄 Rap Karaoke × GTA Lowrider — Новогодний Дуэт")
        self.setMinimumSize(1080, 720)
        self.queue = TrackQueue()
        self.lb = Leaderboard()
        self.tower_mgr = TowerManager()
        self._settings = load_settings()
        if force_fast:
            self._settings["stem_mode"] = "fast"
        self.haute42 = Haute42Controller(global_brightness=int(self._settings.get("haute42_brightness", 65)))
        self._rza_preview = RzaSoundBank(44100)
        self._karaoke: Optional[DuoStageWindow] = None
        self._bg_ai_thread: Optional[BackgroundAiThread] = None
        self._colab_thread: Optional[ColabPackThread] = None
        self._warm_thread: Optional[AutoWarmThread] = None
        self._dl_threads: dict[int, DownloadThread] = {}
        self._dl_seq = 0
        self._build()
        self.setStyleSheet(DARK_STYLE)
        self._connect_haute42(silent=True)
        self._update_status()
        QTimer.singleShot(900, self._schedule_warm)
        # Авто-импорт .osu 4K из ~/Downloads (после скачивания zip из Google Colab)
        self._osu_watch_timer = QTimer(self)
        self._osu_watch_timer.setInterval(3000)
        self._osu_watch_timer.timeout.connect(self._poll_osu_downloads)
        self._osu_watch_timer.start()

    # ── build ─────────────────────────────────────────────────────────────────
    def _build(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        lay = QVBoxLayout(cw)
        lay.setContentsMargins(14, 12, 14, 8)
        lay.setSpacing(10)

        # Верхняя праздничная панель
        top = QHBoxLayout()
        title = QLabel("★ RAP KARAOKE × GTA • НОВЫЙ ГОД ❄")
        title.setStyleSheet("font-size:18px; font-weight:bold; color:#ffd93d; letter-spacing:0.6px;")
        top.addWidget(title)
        top.addStretch()

        self.voice = VoiceWidget()
        self.voice.command.connect(self._handle_voice)
        top.addWidget(self.voice)

        cnt_rza = sum(1 for e in self._rza_preview.load_catalog() if e.get("enabled", True))
        self.rza_btn = QPushButton(f"♪ Тест RZA ({cnt_rza})")
        self.rza_btn.setFixedHeight(38)
        self.rza_btn.setToolTip("Открыть все звуки RZA, послушать каждый и выбрать галочками нужные")
        self.rza_btn.clicked.connect(self._open_rza_picker)
        top.addWidget(self.rza_btn)

        fast_btn = QPushButton("» Быстро")
        fast_btn.setFixedHeight(38)
        fast_btn.setToolTip("Мгновенный запуск через DSP (~2с), не меняя основной режим AI")
        fast_btn.clicked.connect(lambda: self._play_current(force_fast=True))
        top.addWidget(fast_btn)

        play_btn = QPushButton("▶ ПОГНАЛИ!")
        play_btn.setFixedHeight(38)
        play_btn.setStyleSheet(
            "QPushButton { background:#2df08a; color:#081218; border-color:#2df08a; font-size:14px; font-weight:bold; padding: 6px 18px; }"
            "QPushButton:hover { background:#ffd93d; border-color:#ffd93d; color:#081218; }"
        )
        play_btn.clicked.connect(lambda: self._play_current(force_fast=False))
        top.addWidget(play_btn)
        lay.addLayout(top)

        # Панель двоих игроков и Haute42 (2 чистых ряда, без сжатия)
        duo_box = QGroupBox("Новогодний Дуэт: Игрок 1 (Караоке) + Игрок 2 (Бит на Haute42)")
        duo_v = QVBoxLayout(duo_box)
        duo_v.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        row1.addWidget(QLabel("♪ МС (Игрок 1):"))
        self.p1_edit = QLineEdit(self._settings.get("player1_name", "МС Саня"))
        self.p1_edit.setPlaceholderText("Имя вокалиста/рэпера…")
        self.p1_edit.textChanged.connect(lambda t: self._update_player_setting("player1_name", t))
        row1.addWidget(self.p1_edit, stretch=1)

        row1.addWidget(QLabel("♦ Бит (Игрок 2):"))
        self.p2_edit = QLineEdit(self._settings.get("player2_name", "Битмейкер"))
        self.p2_edit.setPlaceholderText("Имя на Haute42…")
        self.p2_edit.textChanged.connect(lambda t: self._update_player_setting("player2_name", t))
        row1.addWidget(self.p2_edit, stretch=1)
        duo_v.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel("Сложность:"))
        self.diff_cb = QComboBox()
        self.diff_cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._diff_keys = list(DIFFICULTIES.keys())
        for dk in self._diff_keys:
            self.diff_cb.addItem(DIFFICULTIES[dk].label)
        cur_dk = self._settings.get("beat_difficulty", "normal")
        if cur_dk in self._diff_keys:
            self.diff_cb.setCurrentIndex(self._diff_keys.index(cur_dk))
        self.diff_cb.currentIndexChanged.connect(
            lambda idx: self._update_player_setting("beat_difficulty", self._diff_keys[idx])
        )
        row2.addWidget(self.diff_cb)

        row2.addWidget(QLabel("Темп:"))
        self.dens_cb = QComboBox()
        self.dens_cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._dens_modes = [
            (0.5, "×0.5 Реже"),
            (1.0, "×1.0 Норм"),
            (1.5, "×1.5 Чаще"),
        ]
        for _, label in self._dens_modes:
            self.dens_cb.addItem(label)
        cur_d = float(self._settings.get("beat_density", 1.0))
        d_idx = min(range(len(self._dens_modes)), key=lambda i: abs(self._dens_modes[i][0] - cur_d))
        self.dens_cb.setCurrentIndex(d_idx)
        self.dens_cb.currentIndexChanged.connect(
            lambda idx: self._update_player_setting("beat_density", self._dens_modes[idx][0])
        )
        row2.addWidget(self.dens_cb)

        row2.addWidget(QLabel("Минус:"))
        self.stem_cb = QComboBox()
        self.stem_cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._stem_modes = [
            ("fast", "DSP ~2с"),
            ("studio", "★ UVR AI"),
            ("raw", "♪ Бэк 0.5с"),
        ]
        for _, label in self._stem_modes:
            self.stem_cb.addItem(label)
        cur_sm = self._settings.get("stem_mode", "fast")
        sm_idx = next((i for i, (k, _) in enumerate(self._stem_modes) if k == cur_sm), 0)
        self.stem_cb.setCurrentIndex(sm_idx)
        self.stem_cb.currentIndexChanged.connect(
            lambda idx: self._update_player_setting("stem_mode", self._stem_modes[idx][0])
        )
        row2.addWidget(self.stem_cb)

        self.duo_chk = QCheckBox("GTA Бит")
        self.duo_chk.setToolTip("Включить ритм-игру GTA Lowrider на Haute42 + RZA-звуки")
        self.duo_chk.setChecked(bool(self._settings.get("duo_mode", True)))
        self.duo_chk.toggled.connect(lambda v: self._update_player_setting("duo_mode", v))
        row2.addWidget(self.duo_chk)

        row2.addStretch()

        self.hw_lbl = QLabel("● Haute42…")
        self.hw_lbl.setStyleSheet("font-weight:bold; color:#ff6b81;")
        row2.addWidget(self.hw_lbl)

        hw_conn_btn = QPushButton("USB")
        hw_conn_btn.setToolTip("Подключить / переподключить Haute42 T13")
        hw_conn_btn.clicked.connect(lambda: self._connect_haute42(silent=False))
        row2.addWidget(hw_conn_btn)

        hw_cal_btn = QPushButton("Кнопки")
        hw_cal_btn.setToolTip("Выбрать пресет или откалибровать 4 кнопки Haute42")
        hw_cal_btn.clicked.connect(self._open_haute_cal)
        row2.addWidget(hw_cal_btn)
        duo_v.addLayout(row2)

        lay.addWidget(duo_box)

        # Tabs
        tabs = QTabWidget()

        qw = QWidget()
        ql = QVBoxLayout(qw)
        ql.setContentsMargins(6, 8, 6, 6)
        self.queue_panel = QueuePanel(self.queue)
        self.queue_panel.play_req.connect(self._play_idx)
        self.queue_panel.export_mp4_req.connect(self._export_mp4_idx)
        self.queue_panel.upgrade_ai_req.connect(self._toggle_bg_ai_upgrade)
        self.queue_panel.colab_osu_req.connect(self._start_colab_pack)
        self.queue_panel.quick_dl_req.connect(self._start_quick_dl)
        self.queue_panel.tracks_added.connect(self._schedule_warm)
        ql.addWidget(self.queue_panel)
        self.tabs = tabs
        tabs.addTab(qw, "≡ Очередь")

        self.towers_panel = TowersPanel(self.tower_mgr)
        self.towers_panel.fight_req.connect(self._start_tower_floor)
        self.towers_panel.download_for_floor_req.connect(self._download_for_tower_floor)
        tabs.addTab(self.towers_panel, "▲ Башни")

        self.lb_panel = LeaderboardPanel(self.lb)
        tabs.addTab(self.lb_panel, "★ Лидерборд")

        self.settings_panel = SettingsPanel(settings=self._settings, haute42=self.haute42)
        tabs.addTab(self.settings_panel, "⚙ Настройки")

        lay.addWidget(tabs)
        self.setStatusBar(QStatusBar())

    def _update_player_setting(self, key: str, val):
        self._settings[key] = val
        if key == "player1_name":
            self._settings["player_name"] = val
        if hasattr(self, "settings_panel"):
            self.settings_panel.s = self._settings

    def _connect_haute42(self, silent: bool = False):
        ok = self.haute42.connect()
        if ok:
            if self.haute42.backend == "gamepad":
                b = [self.haute42.format_button(x) for x in self.haute42.lane_buttons]
                od = self.haute42.format_button(self.haute42.overdrive_button)
                self.hw_lbl.setText(f"● GP2040 [{','.join(b)} ★{od}]")
            else:
                b = [str(x) for x in self.haute42.lane_buttons]
                self.hw_lbl.setText(f"● Haute42 [{','.join(b)} ★{self.haute42.overdrive_button}]")
            self.hw_lbl.setStyleSheet("font-weight:bold; color:#2df08a;")
            self.haute42.set_mode("idle")
        else:
            self.hw_lbl.setText("● Клава (нет Haute42)")
            self.hw_lbl.setStyleSheet("font-weight:bold; color:#ffd93d;")
            if not silent:
                QMessageBox.information(
                    self,
                    "Haute42 не найден",
                    "Контроллер Haute42 T13 не обнаружен на USB Serial.\n"
                    "Проверь кабель (и права dialout) или играй с клавиатуры (Q/W/E/R и стрелки).",
                )

    def _open_haute_cal(self):
        dlg = Haute42CalibrationDialog(self.haute42, self)
        dlg.setStyleSheet(DARK_STYLE)
        dlg.exec()
        if self.haute42.connected:
            if self.haute42.backend == "gamepad":
                b = [self.haute42.format_button(x) for x in self.haute42.lane_buttons]
                od = self.haute42.format_button(self.haute42.overdrive_button)
                self.hw_lbl.setText(f"● GP2040 [{','.join(b)} ★{od}]")
            else:
                b = [str(x) for x in self.haute42.lane_buttons]
                self.hw_lbl.setText(f"● Haute42 [{','.join(b)} ★{self.haute42.overdrive_button}]")

    def _open_rza_picker(self):
        dlg = RzaSoundPickerDialog(self._rza_preview, self)
        dlg.setStyleSheet(DARK_STYLE)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            cnt = sum(1 for e in self._rza_preview.load_catalog() if e.get("enabled", True))
            self.rza_btn.setText(f"♪ Тест RZA ({cnt})")
            self.statusBar().showMessage(f"🎛 Сохранены всратые звуки RZA: активно {cnt} шт.", 3000)

    def _preview_rza_sound(self):
        if not AUDIO_OK:
            QMessageBox.information(self, "Аудио отключено", "sounddevice недоступен.")
            return
        lbl = self._rza_preview.trigger_cursed(gain=0.95, heavy=False)
        out = np.zeros((int(44100 * 0.98), 2), dtype=np.float32)
        self._rza_preview.mix_into(out, 1.0)
        sd.play(np.clip(out, -1.0, 1.0), 44100)
        self.statusBar().showMessage(f"🔊 Всратый звук RZA: {lbl}", 2500)

    def _update_status(self):
        if BACKEND_OK:
            msg = f"🎄 {bk.gpu().info()}  |  Haute42: {'подключен (' + self.haute42.port_name + ')' if self.haute42.connected else 'фолбэк клавиатуры'}"
        else:
            msg = "⚠️  rap_karaoke.py не найден — обработка недоступна"
        self.statusBar().showMessage(msg)

    def _play_current(self, force_fast: bool = False):
        sel_row = self.queue_panel.lst.currentRow()
        if 0 <= sel_row < len(self.queue.items):
            self._play_idx(sel_row, force_fast=force_fast)
        else:
            self._play_idx(self.queue.current, force_fast=force_fast)

    def _play_idx(self, idx: int, force_fast: bool = False):
        if idx < 0 or idx >= len(self.queue.items):
            QMessageBox.information(
                self, "Очередь пуста",
                "Добавь треки через «➕ Файл», «🎄 Сборник ПК» или «⬇️ YT»!",
            )
            return
        self.queue.current = idx
        self.queue.save()
        item = self.queue.items[idx]
        self.queue_panel.refresh()

        data = self._get_processed_data(item, override_stem_mode=("fast" if force_fast else None))
        if data:
            self._open_karaoke(data)

    def _export_mp4_idx(self, idx: int):
        if idx < 0 or idx >= len(self.queue.items):
            return
        item = self.queue.items[idx]
        data = self._get_processed_data(item)
        if not data or not data.get("words"):
            return
        artist = data.get("artist", "")
        title = data.get("title", Path(item["path"]).stem)
        safe_filename = re.sub(r'[\\/*?:"<>|]', "", f"{artist} - {title}" if artist else title) + "_karaoke.mp4"
        save_path = KARAOKE_VIDEOS_DIR / safe_filename
        wpl = int(self._settings.get("words_per_line", 6))
        rd = RenderDialog(data, wpl, save_path, self)
        rd.setStyleSheet(DARK_STYLE)
        if rd.exec() == QDialog.DialogCode.Accepted:
            QMessageBox.information(self, "Готово", f"Видео сохранено:\n{save_path}")

    def _get_processed_data(self, item: dict, override_stem_mode: Optional[str] = None) -> Optional[dict]:
        data = None
        eff_settings = dict(self._settings)
        if override_stem_mode:
            eff_settings["stem_mode"] = override_stem_mode
        stem_mode = eff_settings.get("stem_mode", "fast")
        h = item.get("hash", "")
        cached = bk.best_cached_stems(h) if (BACKEND_OK and h) else None
        timings_path = APP_DIR / f"{h}_timings.json"
        words_cached = None
        if bool(h) and timings_path.exists() and not item.get("force_whisper"):
            try:
                tmp_words = json.load(open(timings_path, encoding="utf-8"))
                if not bk.has_invalid_timings(tmp_words):
                    words_cached = tmp_words
            except Exception:
                words_cached = None

        # В быстром режиме берём любой готовый кэш (AI или DSP); в студийном ждём AI
        if cached and words_cached is not None and (stem_mode != "studio" or cached[2] == "ai"):
            data = {
                "vocals": str(cached[0]),
                "instrumental": str(cached[1]),
                "words": words_cached,
                "candidates": [],
                "file_hash": h,
                "artist": item.get("artist", ""),
                "title": item.get("title", ""),
            }
        else:
            if not BACKEND_OK:
                QMessageBox.warning(self, "Нет бэкенда", "rap_karaoke.py не найден.")
                return None

            dlg = ProcessingDialog(item, eff_settings, self)
            dlg.setStyleSheet(DARK_STYLE)
            if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.result_data:
                return None
            data = dlg.result_data

            want_dialog = bool(data.get("candidates")) and (
                not bool(self._settings.get("auto_select_lyrics", True)) or bool(item.get("pick_lyrics"))
            )
            item["pick_lyrics"] = False
            if want_dialog:
                confirm = LyricsConfirmDialog(data["candidates"], data["artist"], data["title"], self)
                confirm.setStyleSheet(DARK_STYLE)
                if confirm.exec() == QDialog.DialogCode.Accepted and confirm.selected:
                    sel = confirm.selected
                    h = data["file_hash"]
                    if sel.get("words"):
                        data["words"] = sel["words"]
                        with open(APP_DIR / f"{h}_timings.json", "w", encoding="utf-8") as f:
                            json.dump(data["words"], f, ensure_ascii=False)
                    elif sel.get("plain") and BACKEND_OK:
                        self.statusBar().showMessage(f"⚙ Выравниваем выбранный текст [{sel.get('source', '')}]…")
                        QApplication.processEvents()
                        model = self._settings.get("model", "tiny")
                        if self._settings.get("stem_mode", "fast") != "studio" and model in ("medium", "large", "large-v3"):
                            model = "tiny"
                        lang = self._settings.get("lang", "ru")
                        aligned = bk.get_timings(
                            Path(data["vocals"]), h, None, sel["plain"], model, lang,
                            no_align=False, force_whisper=True,
                        )
                        if aligned:
                            data["words"] = aligned
                            with open(APP_DIR / f"{h}_timings.json", "w", encoding="utf-8") as f:
                                json.dump(data["words"], f, ensure_ascii=False)

        self.queue_panel.refresh()
        return data

    def _toggle_bg_ai_upgrade(self):
        if self._bg_ai_thread and self._bg_ai_thread.isRunning():
            self._bg_ai_thread.cancel()
            self.queue_panel.ai_btn.setText("★ Прокачать AI")
            self.statusBar().showMessage("⏹ Фоновая AI-обработка остановлена", 3000)
            return
        if not self.queue.items:
            QMessageBox.information(self, "Пусто", "Сначала добавь треки в очередь.")
            return
        self._bg_ai_thread = BackgroundAiThread(self.queue.items, self._settings)
        self._bg_ai_thread.status.connect(self.statusBar().showMessage)
        self._bg_ai_thread.track_upgraded.connect(self.queue_panel.refresh)
        self._bg_ai_thread.finished.connect(self._on_bg_ai_done)
        self.queue_panel.ai_btn.setText("⏹ Стоп AI")
        self._bg_ai_thread.start()

    def _on_bg_ai_done(self):
        self.queue_panel.ai_btn.setText("★ Прокачать AI")
        self.queue_panel.refresh()

    def _start_colab_pack(self):
        if self._colab_thread and self._colab_thread.isRunning():
            return
        if not self.queue.items:
            QMessageBox.information(self, "Пусто", "Сначала добавь треки в очередь.")
            return
        diff_key = str(self._settings.get("beat_difficulty", "normal"))
        self.queue_panel.colab_btn.setEnabled(False)
        self.queue_panel.colab_btn.setText("📦 Сборка…")
        self._colab_thread = ColabPackThread(self.queue.items, APP_DIR, diff_key=diff_key)
        self._colab_thread.status.connect(self.statusBar().showMessage)
        self._colab_thread.done.connect(self._on_colab_pack_done)
        self._colab_thread.failed.connect(self._on_colab_pack_failed)
        self._colab_thread.start()

    def _on_colab_pack_done(self, zip_path: str, count: int):
        self.queue_panel.colab_btn.setEnabled(True)
        self.queue_panel.colab_btn.setText("🎯 .OSU Colab")
        if count <= 0:
            QMessageBox.information(self, "Всё готово", "У всех треков в очереди уже подключены .osu 4K карты!")
            return
        zp = Path(zip_path)
        try:
            import webbrowser
            webbrowser.open("https://colab.research.google.com/")
            if sys.platform == "win32":
                os.startfile(str(zp.parent))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(zp.parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.Popen(["xdg-open", str(zp.parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        self.statusBar().showMessage(
            f"📦 {count} треков → {zp.name}! Запусти generate_osu_colab.ipynb (T4) — zip с картами подхватится сам!",
            12000,
        )
        QMessageBox.information(
            self,
            "Пакет для Colab T4 готов!",
            f"Собрано треков (уже с .mp3 по MD5): {count}\n\n"
            f"В папке {zp.parent} лежат:\n"
            f"• {zp.name}\n"
            f"• generate_osu_colab.ipynb\n\n"
            "В открывшемся Google Colab:\n"
            "1) Загрузи generate_osu_colab.ipynb (выбери T4 GPU)\n"
            "2) Запусти ячейки и загрузи rap_karaoke_pack_for_colab.zip\n"
            "3) Когда Colab сам скачает rap_karaoke_osu_charts.zip — приложение АВТОМАТИЧЕСКИ подключит все .osu 4K и зажжёт [🎯 .OSU]!",
        )

    def _on_colab_pack_failed(self, err: str):
        self.queue_panel.colab_btn.setEnabled(True)
        self.queue_panel.colab_btn.setText("🎯 .OSU Colab")
        QMessageBox.warning(self, "Ошибка сборки Colab", f"Не удалось собрать zip:\n{err[:300]}")

    def _poll_osu_downloads(self):
        try:
            cnt, src_name = mapperatorinator_runner.scan_and_auto_import_downloads(APP_DIR)
            if cnt > 0:
                self.queue_panel.refresh()
                self.statusBar().showMessage(
                    f"🎯 Авто-импорт .osu 4K: подключено {cnt} карт из {src_name}!",
                    9000,
                )
        except Exception:
            pass

    def _start_quick_dl(self, raw: str):
        is_url = raw.startswith(("http://", "https://", "www."))
        self._dl_seq += 1
        jid = self._dl_seq
        short = raw[:38]
        self.queue_panel.set_download_progress(jid, 0, short)
        dt = DownloadThread(raw, str(DOWNLOADS_DIR), is_url=is_url)
        self._dl_threads[jid] = dt
        dt.progress_pct.connect(lambda pct, lbl, j=jid: self.queue_panel.set_download_progress(j, pct, lbl))
        dt.finished.connect(lambda fp, j=jid: self._on_quick_dl_done(j, fp))
        dt.error.connect(lambda err, j=jid: (
            self.queue_panel.remove_download_job(j),
            self._dl_threads.pop(j, None),
            self.statusBar().showMessage(f"❌ Ошибка загрузки: {err[:80]}", 5000),
        ))
        dt.start()

    def _on_quick_dl_done(self, jid: int, path: str):
        self.queue_panel.remove_download_job(jid)
        self._dl_threads.pop(jid, None)
        artist, title = self.queue_panel._parse_filename(path)
        self.queue.add_unique(path, artist, title)
        self.queue_panel.refresh()
        self.statusBar().showMessage(f"✓ Скачано в очередь: {title}", 3500)
        self._schedule_warm()

    def _schedule_warm(self):
        if self._karaoke is not None and self._karaoke.isVisible():
            return
        if self._bg_ai_thread and self._bg_ai_thread.isRunning():
            return
        if self._warm_thread and self._warm_thread.isRunning():
            return
        if not self.queue.items or not BACKEND_OK:
            return
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return
        cur = self.queue.current
        ordered = self.queue.items[cur:] + self.queue.items[:cur]
        self._warm_thread = AutoWarmThread(ordered[:3], self._settings)
        self._warm_thread.status.connect(self.statusBar().showMessage)
        self._warm_thread.track_warmed.connect(self.queue_panel.refresh)
        self._warm_thread.start()

    def _start_tower_floor(self, ctx: dict):
        tpath = str(ctx.get("track_path", ""))
        if not tpath or not Path(tpath).exists():
            QMessageBox.warning(self, "Нет трека", "Сначала привяжи MP3 или скачай трек на этот этаж.")
            return
        self.statusBar().showMessage(f"▲ Загружаем этаж {ctx.get('floor', 1)}: {Path(tpath).stem[:40]}…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            artist, title = self.queue_panel._parse_filename(tpath)
            if BACKEND_OK:
                h = bk.get_file_hash(Path(tpath))
            else:
                import hashlib
                h = hashlib.md5(Path(tpath).read_bytes()[:65536]).hexdigest()
            item = {"path": tpath, "artist": artist, "title": title, "hash": h}
            data = self._get_processed_data(item)
            if data:
                self._open_karaoke(data, tower_context=ctx)
        finally:
            QApplication.restoreOverrideCursor()

    def _download_for_tower_floor(self, tower_id: str, floor_num: int, query: str):
        is_url = query.startswith(("http://", "https://", "www."))
        self._dl_seq += 1
        jid = self._dl_seq
        dt = DownloadThread(query, str(DOWNLOADS_DIR), is_url=is_url)
        self._dl_threads[jid] = dt
        dt.progress.connect(self.statusBar().showMessage)
        dt.finished.connect(lambda fp, j=jid, tn=tower_id, fn=floor_num, q=query: (
            self._dl_threads.pop(j, None),
            self.tower_mgr.set_floor_track(tn, fn, fp, query=q),
            self.towers_panel.refresh(),
            self.statusBar().showMessage(f"🗼 Этаж {fn}: скачан {Path(fp).stem}", 4000),
        ))
        dt.error.connect(lambda err, j=jid: (
            self._dl_threads.pop(j, None),
            self.statusBar().showMessage(f"❌ Ошибка загрузки для башни: {err[:80]}", 5000),
        ))
        dt.start()

    def _open_karaoke(self, data: dict, tower_context: Optional[dict] = None):
        # Останавливаем фоновый AI и прогрев, чтобы не забирали CPU у игры и звука
        if self._warm_thread and self._warm_thread.isRunning():
            self._warm_thread.cancel()
            self._warm_thread.wait(400)
        if self._bg_ai_thread and self._bg_ai_thread.isRunning():
            self._bg_ai_thread.cancel()
            self._bg_ai_thread.wait(500)
            self.queue_panel.ai_btn.setText("★ Прокачать AI")
        if self._karaoke:
            self._karaoke.close()
            self._karaoke.deleteLater()
            self._karaoke = None
        save_settings(self._settings)
        duo_mode = True if tower_context else bool(self._settings.get("duo_mode", True))
        win = DuoStageWindow(data, self._settings, haute42=self.haute42, duo_mode=duo_mode, tower_context=tower_context)
        win.session_finished.connect(self._on_karaoke_closed)
        self._karaoke = win
        win.showMaximized()
        win.start()

    def _on_karaoke_closed(self, summary: dict):
        stage = self._karaoke
        total_notes = summary.get("perfect", 0) + summary.get("good", 0) + summary.get("miss", 0)
        if summary.get("team_score", 0) > 0 or total_notes >= 3 or summary.get("rza_fails", 0) >= 1:
            self.lb.add_duo(summary)
            self.lb_panel.refresh()

        tctx = summary.get("tower_context")
        if tctx and summary.get("tower_victory"):
            self.tower_mgr.mark_floor_cleared(tctx["tower_id"], int(tctx["floor"]), int(summary.get("team_score", 0)))
            self.towers_panel.refresh()

        res_dlg = DuoResultsDialog(summary, self)
        res_dlg.setStyleSheet(DARK_STYLE)
        res_dlg.exec()
        if res_dlg.action == "replay":
            if stage is not None:
                stage.showMaximized()
                stage.restart_round()
            else:
                self._play_current()
        else:
            if stage is not None:
                self._karaoke = None
                stage.deleteLater()
            if tctx:
                won = bool(summary.get("tower_victory", False))
                if res_dlg.action == "next" and won:
                    tw = self.tower_mgr.get_tower(tctx["tower_id"])
                    nxt_f = int(tctx["floor"]) + 1
                    nxt_fl = next((f for f in (tw or {}).get("floors", []) if int(f.get("floor", 0)) == nxt_f), None)
                    if tw and nxt_fl and nxt_fl.get("track_path") and Path(nxt_fl["track_path"]).exists():
                        nxt_ctx = {
                            "tower_id": tw["id"],
                            "tower_name": tw["name"],
                            "arena_bg": tw.get("arena_bg", ""),
                            "accent_color": tw.get("accent_color", "#ffd93d"),
                            "floor": int(nxt_fl["floor"]),
                            "total_floors": len(tw.get("floors", [])),
                            "enemy_name": nxt_fl.get("enemy_name", "ВРАГ"),
                            "enemy_sprite": nxt_fl.get("enemy_sprite", ""),
                            "difficulty": nxt_fl.get("difficulty", "normal"),
                            "density": float(nxt_fl.get("density", 1.0)),
                            "is_boss": bool(nxt_fl.get("is_boss", False)),
                            "track_path": nxt_fl.get("track_path", ""),
                            "hardcore_ko": bool(tctx.get("hardcore_ko", False)),
                        }
                        self._start_tower_floor(nxt_ctx)
                        return
                self.tabs.setCurrentWidget(self.towers_panel)
            elif res_dlg.action == "next" and self.queue.items:
                nxt = (self.queue.current + 1) % len(self.queue.items)
                self._play_idx(nxt)
            else:
                self._schedule_warm()

    # ── voice commands ─────────────────────────────────────────────────────────
    def _handle_voice(self, text: str):
        low = text.lower()
        triggers_hum = any(k in low for k in ["напеть", "напой", "насвисти"])
        triggers_stop = any(k in low for k in ["стоп", "пауза", "stop", "pause"])

        if triggers_stop and self._karaoke:
            self._karaoke._toggle_pause()
            return
        if triggers_hum:
            self._hum_search()
            return

        query = ""
        for kw in ["следующий трек", "следующий", "добавить", "добавь", "поставить", "next"]:
            if kw in low:
                query = text[low.find(kw) + len(kw) :].strip()
                break
        if not query:
            query = text.strip()

        if query:
            match = self._fuzzy_queue(query)
            if match is not None:
                self.statusBar().showMessage(f"🎵 Ставим: {self.queue.items[match]['title']}")
                self._play_idx(match)
                return
            self.statusBar().showMessage(f"⬇️ Качаем: {query}…")
            self._auto_dl(query)
        else:
            self.statusBar().showMessage(f"🎙 Не понял: «{text[:60]}»")

    def _fuzzy_queue(self, q: str) -> Optional[int]:
        q_words = set(q.lower().split())
        best, bi = 0, None
        for i, item in enumerate(self.queue.items):
            t = f"{item.get('artist', '')} {item.get('title', '')}".lower()
            score = len(q_words & set(t.split()))
            if score > best:
                best, bi = score, i
        return bi if best >= max(1, len(q_words) // 2) else None

    def _auto_dl(self, query: str):
        self._dl_thread = DownloadThread(query, str(DOWNLOADS_DIR), is_url=False)
        self._dl_thread.progress.connect(self.statusBar().showMessage)
        self._dl_thread.finished.connect(self._on_auto_dl)
        self._dl_thread.error.connect(lambda e: self.statusBar().showMessage(f"❌ {e[:80]}"))
        self._dl_thread.start()

    def _on_auto_dl(self, path: str):
        if not BACKEND_OK:
            self.statusBar().showMessage("❌ Ошибка: бэкенд не найден для парсинга имени.", 5000)
            return
        artist, title = bk.guess_meta(Path(path).name)
        self.queue.add_unique(path, artist, title)
        self.queue_panel.refresh()
        self.statusBar().showMessage(f"✅ Скачано: {title}")

    def _hum_search(self):
        self.statusBar().showMessage("🎵 Напой мелодию (5 сек)…")
        self._hum_thread = VoiceThread(5.0)
        self._hum_thread.recognized.connect(self._on_hum)
        self._hum_thread.start()

    def _on_hum(self, text: str):
        clean = re.sub(r"[^а-яёa-z0-9\s]", "", text.lower()).strip()
        if clean and not clean.startswith("❌"):
            self.statusBar().showMessage(f"🔍 Ищем по напевке: {clean}…")
            self._auto_dl(clean)
        else:
            self.statusBar().showMessage("🤔 Напевка не распознана, попробуй текстом")

    # ── close ─────────────────────────────────────────────────────────────────
    def closeEvent(self, e):
        save_settings(self._settings)
        self.queue.save()
        if self._warm_thread and self._warm_thread.isRunning():
            self._warm_thread.cancel()
            self._warm_thread.wait(400)
        if self._bg_ai_thread and self._bg_ai_thread.isRunning():
            self._bg_ai_thread.cancel()
            self._bg_ai_thread.wait(500)
        if self._karaoke:
            self._karaoke.close()
            self._karaoke.deleteLater()
            self._karaoke = None
        self.haute42.disconnect()
        super().closeEvent(e)


# ══════════════════════════════════════════════════════════════════════════════
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Rap Karaoke — Новогодний Дуэт")
    app.setDesktopFileName("rap-karaoke-ny")
    app.setStyle("Fusion")
    icon_path = Path(__file__).parent / "rap-karaoke-ny.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win = MainWindow(force_fast=("--fast" in sys.argv))
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()