"""
tekken_arena.py — Режим Башен Mortal Kombat + 1-на-1 спрайтовый файтинг в стиле Tekken.

Файлы ассетов (кладутся по именам из towers.json, расширение .png/.jpeg/.jpg/.webp):
  assets/brawler/shish.png              — 4x2 лист героя (или hero_sheet.png)
  assets/towers/splash_tower_1.png      — сплеш-арт обложки башни 1
  assets/towers/arena_tower_1.jpg       — фон арены 1-на-1 для башни 1
  assets/towers/enemy_t1_f1.png         — 2x2 спрайт врага (idle, attack, hurt, dead)
  assets/towers/boss_tower_1.png        — 2x2 спрайт босса башни 1
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from beat_engine import DIFFICULTIES
from street_brawler import _slice_grid_sheet


# ══════════════════════════════════════════════════════════════════════════════
#  КОНФИГ БАШЕН (towers.json) И ПРОГРЕСС (tower_progress.json)
# ══════════════════════════════════════════════════════════════════════════════
DEFAULT_TOWERS_DATA: dict = {
    "version": 1,
    "towers": [
        {
            "id": "tower_1",
            "name": "БАШНЯ 1",
            "subtitle": "Разминочная (Easy → Hard)",
            "splash_art": "splash_tower_1",
            "arena_bg": "arena_tower_1",
            "accent_color": "#2df08a",
            "floors": [
                {
                    "floor": 1,
                    "enemy_name": "ПРОТИВНИК 1-1",
                    "enemy_sprite": "enemy_t1_f1",
                    "enemy_splash": "splash_t1_f1",
                    "difficulty": "easy",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 2,
                    "enemy_name": "ПРОТИВНИК 1-2",
                    "enemy_sprite": "enemy_t1_f2",
                    "enemy_splash": "splash_t1_f2",
                    "difficulty": "normal",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 3,
                    "enemy_name": "ПРОТИВНИК 1-3",
                    "enemy_sprite": "enemy_t1_f3",
                    "enemy_splash": "splash_t1_f3",
                    "difficulty": "normal",
                    "density": 1.25,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 4,
                    "enemy_name": "BOSS: БАШНЯ 1",
                    "enemy_sprite": "boss_tower_1",
                    "enemy_splash": "splash_boss_tower_1",
                    "difficulty": "hard",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                    "is_boss": True,
                },
            ],
        },
        {
            "id": "tower_2",
            "name": "БАШНЯ 2",
            "subtitle": "Средняя (Normal → Hard+)",
            "splash_art": "splash_tower_2",
            "arena_bg": "arena_tower_2",
            "accent_color": "#4ce8ff",
            "floors": [
                {
                    "floor": 1,
                    "enemy_name": "ПРОТИВНИК 2-1",
                    "enemy_sprite": "enemy_t2_f1",
                    "enemy_splash": "splash_t2_f1",
                    "difficulty": "normal",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 2,
                    "enemy_name": "ПРОТИВНИК 2-2",
                    "enemy_sprite": "enemy_t2_f2",
                    "enemy_splash": "splash_t2_f2",
                    "difficulty": "normal",
                    "density": 1.25,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 3,
                    "enemy_name": "ПРОТИВНИК 2-3",
                    "enemy_sprite": "enemy_t2_f3",
                    "enemy_splash": "splash_t2_f3",
                    "difficulty": "hard",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 4,
                    "enemy_name": "BOSS: БАШНЯ 2",
                    "enemy_sprite": "boss_tower_2",
                    "enemy_splash": "splash_boss_tower_2",
                    "difficulty": "hard",
                    "density": 1.25,
                    "track_path": "",
                    "track_query": "",
                    "is_boss": True,
                },
            ],
        },
        {
            "id": "tower_3",
            "name": "БАШНЯ 3",
            "subtitle": "Хардкор (Hard → Chaos)",
            "splash_art": "splash_tower_3",
            "arena_bg": "arena_tower_3",
            "accent_color": "#ff477e",
            "floors": [
                {
                    "floor": 1,
                    "enemy_name": "ПРОТИВНИК 3-1",
                    "enemy_sprite": "enemy_t3_f1",
                    "enemy_splash": "splash_t3_f1",
                    "difficulty": "normal",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 2,
                    "enemy_name": "ПРОТИВНИК 3-2",
                    "enemy_sprite": "enemy_t3_f2",
                    "enemy_splash": "splash_t3_f2",
                    "difficulty": "hard",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 3,
                    "enemy_name": "ПРОТИВНИК 3-3",
                    "enemy_sprite": "enemy_t3_f3",
                    "enemy_splash": "splash_t3_f3",
                    "difficulty": "hard",
                    "density": 1.35,
                    "track_path": "",
                    "track_query": "",
                },
                {
                    "floor": 4,
                    "enemy_name": "BOSS: БАШНЯ 3",
                    "enemy_sprite": "boss_tower_3",
                    "enemy_splash": "splash_boss_tower_3",
                    "difficulty": "chaos",
                    "density": 1.0,
                    "track_path": "",
                    "track_query": "",
                    "is_boss": True,
                },
            ],
        },
    ],
}


_SPRITE_CACHE: dict[str, dict[str, QPixmap]] = {}


def resolve_asset_path(name: str, base_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Ищет картинку по имени из JSON (без расширения или с ним):
    1) assets/towers/<name>.(png|jpeg|jpg|webp)
    2) assets/brawler/<name>.(png|jpeg|jpg|webp)
    3) прямой путь, если указан файл.
    """
    if not name:
        return None
    root = base_dir or Path(__file__).resolve().parent
    direct = Path(name)
    if direct.exists() and direct.is_file():
        return direct
    for sub in (root / "assets" / "towers", root / "assets" / "brawler", root / "assets"):
        if not sub.exists():
            continue
        cand = sub / name
        if cand.exists() and cand.is_file():
            return cand
        for ext in (".png", ".jpeg", ".jpg", ".webp"):
            p = sub / f"{name}{ext}"
            if p.exists() and p.is_file():
                return p
    return None


class TowerManager:
    """Управляет towers.json и прогрессом прохождения башен."""

    def __init__(self, config_path: Optional[Path] = None, progress_path: Optional[Path] = None) -> None:
        base = Path(__file__).resolve().parent
        cache_dir = Path.home() / ".cache" / "rap_karaoke"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = config_path or (base / "towers.json")
        self.progress_path = progress_path or (cache_dir / "tower_progress.json")
        self.towers: list[dict] = []
        self.progress: dict = {}
        self.load()

    def load(self) -> None:
        if not self.config_path.exists():
            self.towers = json.loads(json.dumps(DEFAULT_TOWERS_DATA["towers"]))
            self.save_config()
        else:
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                self.towers = list(raw.get("towers", []))
            except Exception:
                self.towers = json.loads(json.dumps(DEFAULT_TOWERS_DATA["towers"]))

        if self.progress_path.exists():
            try:
                self.progress = json.loads(self.progress_path.read_text(encoding="utf-8"))
            except Exception:
                self.progress = {}

    def save_config(self) -> None:
        payload = {"version": 1, "towers": self.towers}
        self.config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_progress(self) -> None:
        self.progress_path.write_text(json.dumps(self.progress, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_tower(self, tower_id: str) -> Optional[dict]:
        return next((t for t in self.towers if t.get("id") == tower_id), None)

    def cleared_floors(self, tower_id: str) -> set[int]:
        return set(int(x) for x in self.progress.get(tower_id, {}).get("cleared_floors", []))

    def is_floor_unlocked(self, tower_id: str, floor_num: int, free_play: bool = False) -> bool:
        if free_play or floor_num <= 1:
            return True
        return (floor_num - 1) in self.cleared_floors(tower_id)

    def mark_floor_cleared(self, tower_id: str, floor_num: int, score: int) -> None:
        entry = self.progress.setdefault(tower_id, {"cleared_floors": [], "best_scores": {}})
        cleared = set(int(x) for x in entry.get("cleared_floors", []))
        cleared.add(int(floor_num))
        entry["cleared_floors"] = sorted(cleared)
        best_map = entry.setdefault("best_scores", {})
        fk = str(floor_num)
        best_map[fk] = max(int(best_map.get(fk, 0)), int(score))
        self.save_progress()

    def reset_tower_progress(self, tower_id: str) -> None:
        self.progress.pop(tower_id, None)
        self.save_progress()

    def set_floor_track(self, tower_id: str, floor_num: int, track_path: str, query: str = "") -> None:
        t = self.get_tower(tower_id)
        if not t:
            return
        for f in t.get("floors", []):
            if int(f.get("floor", 0)) == int(floor_num):
                f["track_path"] = str(track_path)
                if query:
                    f["track_query"] = query
                break
        self.save_config()

    def set_floor_difficulty(self, tower_id: str, floor_num: int, diff_key: str) -> None:
        t = self.get_tower(tower_id)
        if not t:
            return
        for f in t.get("floors", []):
            if int(f.get("floor", 0)) == int(floor_num):
                f["difficulty"] = diff_key
                break
        self.save_config()


# ══════════════════════════════════════════════════════════════════════════════
#  КЭШИРОВАННАЯ ЗАГРУЗКА СПРАЙТОВ (С УМНЫМ ПОИСКОМ АЛЬФА-ЗАЗОРОВ ИЗ STREET_BRAWLER)
# ══════════════════════════════════════════════════════════════════════════════
def _load_hero_sprites(base_dir: Optional[Path] = None) -> dict[str, QPixmap]:
    """
    Приоритет:
    1) единый 4x2 лист shish / hero_sheet / hero
    2) пара 2x2 листов hero_1 + hero_2
    """
    key_root = str((base_dir or Path(__file__).resolve().parent).resolve())
    for stem in ("shish", "hero_sheet", "hero"):
        p_sheet = resolve_asset_path(stem, base_dir)
        if p_sheet is None:
            continue
        ck = f"hero:{key_root}:{p_sheet.resolve()}"
        if ck in _SPRITE_CACHE:
            return _SPRITE_CACHE[ck]
        img = QImage(str(p_sheet))
        if not img.isNull() and img.width() > img.height() * 1.15:
            res = _slice_grid_sheet(
                p_sheet, 4, 2,
                ("idle", "walk", "jab", "cross", "front_kick", "back_kick", "hurt", "victory"),
            )
            _SPRITE_CACHE[ck] = res
            return res

    res: dict[str, QPixmap] = {}
    p1 = resolve_asset_path("hero_1", base_dir)
    p2 = resolve_asset_path("hero_2", base_dir)
    if p1:
        res.update(_slice_grid_sheet(p1, 2, 2, ("idle", "cross", "front_kick", "back_kick")))
    if p2:
        res.update(_slice_grid_sheet(p2, 2, 2, ("walk", "jab", "hurt", "victory")))
    return res


def _load_enemy_sprites(sprite_name: str, is_boss: bool, base_dir: Optional[Path] = None) -> dict[str, QPixmap]:
    """Ищет спрайт врага по имени из JSON; пока плейсхолдер — подхватывает boss/goblin из assets/brawler."""
    p = resolve_asset_path(sprite_name, base_dir)
    if p is None:
        p = resolve_asset_path("boss" if is_boss else "goblin", base_dir)
    if p is None:
        return {}
    ck = f"enemy:{p.resolve()}"
    if ck in _SPRITE_CACHE:
        return _SPRITE_CACHE[ck]
    img = QImage(str(p))
    if img.isNull():
        return {}
    if img.width() > img.height() * 1.15:
        res = _slice_grid_sheet(p, 4, 2, ("idle", "walk", "attack", "attack2", "kick", "special", "hurt", "dead"))
    else:
        res = _slice_grid_sheet(p, 2, 2, ("idle", "attack", "hurt", "dead"), flip_keys=("hurt",))
    _SPRITE_CACHE[ck] = res
    return res


# ══════════════════════════════════════════════════════════════════════════════
#  ЭФФЕКТЫ И 1-НА-1 TEKKEN-АРЕНА
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class _FightSpark:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    life: float
    max_life: float
    color: QColor


@dataclass
class _FightText:
    text: str
    x: float
    y: float
    life: float
    max_life: float
    color: QColor
    big: bool = False


class TekkenArena:
    """
    1-на-1 файтинг-арена в стиле Tekken / Mortal Kombat для DuoStageWindow.
    Совместима по интерфейсу со StreetBrawler (build_level, reset, on_hit, on_miss, on_overdrive, update, paint).
    """

    MOVE_KEYS = ("jab", "cross", "front_kick", "back_kick")
    MOVE_COLORS = (
        QColor(76, 232, 255),
        QColor(255, 75, 130),
        QColor(45, 240, 140),
        QColor(255, 217, 61),
    )

    def __init__(self, tower_context: dict, base_dir: Optional[Path] = None) -> None:
        self.ctx = dict(tower_context or {})
        self.base_dir = base_dir or Path(__file__).resolve().parent

        self.tower_name = str(self.ctx.get("tower_name", "БАШНЯ"))
        self.floor_num = int(self.ctx.get("floor", 1))
        self.total_floors = int(self.ctx.get("total_floors", 4))
        self.enemy_name = str(self.ctx.get("enemy_name", "СОПЕРНИК"))
        self.is_boss = bool(self.ctx.get("is_boss", False))
        self.hardcore_ko = bool(self.ctx.get("hardcore_ko", False))
        self.accent_col = QColor(str(self.ctx.get("accent_color", "#ffd93d")))

        self._raw_hero = _load_hero_sprites(self.base_dir)
        self._raw_enemy = _load_enemy_sprites(str(self.ctx.get("enemy_sprite", "")), self.is_boss, self.base_dir)
        bg_p = resolve_asset_path(str(self.ctx.get("arena_bg", "")), self.base_dir) or resolve_asset_path("bg_street", self.base_dir)
        self._raw_bg: Optional[QPixmap] = QPixmap(str(bg_p)) if bg_p else None
        if self._raw_bg is not None and self._raw_bg.isNull():
            self._raw_bg = None

        self._cache_sz: tuple[int, int] = (0, 0)
        self._bg_pm: Optional[QPixmap] = None
        self._hero_pm: dict[str, QPixmap] = {}
        self._enemy_pm: dict[str, QPixmap] = {}

        self._notes_ref: list = []
        self._duration: float = 180.0
        self._diff_key: str = "normal"

        self.hero_max_hp: float = 100.0
        self.hero_hp: float = 100.0
        self.enemy_max_hp: float = 100.0
        self.enemy_hp: float = 100.0

        self.hero_state: str = "idle"    # idle | attack | hurt | victory | defeated
        self.hero_state_t: float = 0.0
        self.hero_move: int = 0
        self.combo_step: int = 0
        self.combo_hits: int = 0
        self.ko_count: int = 0

        self.enemy_state: str = "idle"   # idle | attack | hurt | dead
        self.enemy_state_t: float = 0.0

        self._hero_lunge: float = 0.0
        self._enemy_knock: float = 0.0
        self._enemy_knock_y: float = 0.0
        self._enemy_knock_vy: float = 0.0
        self._cam_shake: float = 0.0
        self._flash_alpha: float = 0.0
        self._hit_arc_t: float = 0.0
        self._hit_arc_move: int = 0
        self._intro_t: float = 2.4
        self._tag_assist_glow: float = 0.0

        self.is_victory: bool = False
        self.is_defeat: bool = False

        self._sparks: list[_FightSpark] = []
        self._texts: list[_FightText] = []
        self._rng_state: int = 7772026

        self._f_hud = QFont("DejaVu Sans", 9, QFont.Weight.Bold)
        self._f_name = QFont("DejaVu Sans", 10, QFont.Weight.Bold)
        self._f_hit = QFont("DejaVu Sans", 13, QFont.Weight.Bold)
        self._f_banner = QFont("DejaVu Sans", 20, QFont.Weight.Bold)

    @property
    def boss_defeated(self) -> bool:
        return self.is_victory

    def _rand(self) -> float:
        self._rng_state = (1664525 * self._rng_state + 1013904223) & 0xFFFFFFFF
        return self._rng_state / 4294967296.0

    def build_level(self, notes: list, duration: float, diff_key: str = "normal") -> None:
        self._notes_ref = list(notes or [])
        self._duration = max(10.0, float(duration or 180.0))
        self._diff_key = diff_key
        self.reset()

    def reset(self) -> None:
        # Честный бюджет урона (по каждой ноте аккорда + бонусу завершения холда + множителям)
        est_dmg = 0.0
        for n in self._notes_ref:
            is_ch = getattr(n, "chord_id", -1) != -1
            dur_n = float(getattr(n, "duration", 0.0))
            d = (1.35 + (0.45 if is_ch else 0.0)) * 1.14
            if dur_n >= 0.38:
                d += 1.85 * 1.14
            est_dmg += d
        if est_dmg <= 0.0:
            est_dmg = max(40.0, self._duration * 0.9)

        # Обычного врага можно добить к ~76–84% трека, босса — к ~86–93% (при хорошей игре!)
        ratio = 0.88 if self.is_boss else 0.78
        self.enemy_max_hp = float(max(36.0, round(est_dmg * ratio)))
        self.enemy_hp = self.enemy_max_hp
        self.hero_max_hp = 100.0
        self.hero_hp = self.hero_max_hp

        self.hero_state = "idle"
        self.hero_state_t = 0.0
        self.hero_move = 0
        self.combo_step = 0
        self.combo_hits = 0
        self.ko_count = 0

        self.enemy_state = "idle"
        self.enemy_state_t = 0.0
        self._hero_lunge = 0.0
        self._enemy_knock = 0.0
        self._enemy_knock_y = 0.0
        self._enemy_knock_vy = 0.0
        self._cam_shake = 0.0
        self._flash_alpha = 0.0
        self._hit_arc_t = 0.0
        self._intro_t = 2.4
        self._tag_assist_glow = 0.0
        self.is_victory = False
        self.is_defeat = False
        self._sparks.clear()
        self._texts.clear()

    def on_hit(
        self,
        lane_idx: int,
        strong: bool = False,
        is_chord: bool = False,
        is_finisher: bool = False,
        overdrive: bool = False,
    ) -> None:
        self.combo_hits += 1
        if is_finisher or is_chord or (self.combo_step == 3):
            move = 3
            self.combo_step = 0
        else:
            move = self.combo_step
            self.combo_step = (self.combo_step + 1) % 4

        self.hero_move = move
        self.hero_state = "attack"
        self.hero_state_t = 0.30 if move == 3 else 0.22
        self._hero_lunge = 34.0 if move == 3 else 20.0
        self._hit_arc_t = 0.24 if move == 3 else 0.16
        self._hit_arc_move = move

        self.hero_hp = min(self.hero_max_hp, self.hero_hp + (1.4 if strong else 0.7))

        if self.is_victory:
            return

        dmg = 1.0 + (0.28 if strong else 0.0) + (0.55 if move == 3 else 0.0) + (0.45 if is_chord else 0.0)
        if overdrive:
            dmg *= 1.75
        if self._tag_assist_glow > 0.2:
            dmg *= 1.20

        self.enemy_hp = max(0.0, self.enemy_hp - dmg)
        col = self.MOVE_COLORS[move]
        self._spawn_sparks(11 if move == 3 else 5, col, to_enemy=True, burst=(move == 3))

        if self.enemy_hp <= 0.0:
            self.is_victory = True
            self.ko_count = 1
            self.enemy_state = "dead"
            self._enemy_knock = 44.0
            self._enemy_knock_vy = -210.0
            self.hero_state = "victory"
            self._cam_shake = 1.0
            self._flash_alpha = 0.90
            self._texts.clear()
            self._spawn_sparks(14, QColor(255, 225, 65), to_enemy=True, burst=True)
            self._spawn_text("K.O.!! YOU WIN!", 0.0, -96.0, QColor(255, 225, 65), big=True)
        else:
            self.enemy_state = "hurt"
            self.enemy_state_t = 0.24
            self._enemy_knock = 24.0 if move == 3 else 12.0
            if move == 3:
                self._cam_shake = 0.42
                lbl = "COUNTER!!" if is_chord else (f"{self.combo_hits} HITS!" if self.combo_hits >= 2 else "SMASH!")
                self._spawn_text(lbl, 46.0, -84.0, col, big=is_chord)

    def on_miss(self, heavy: bool = False) -> None:
        self.combo_hits = 0
        self.combo_step = 0
        if self.is_victory:
            return
        self.hero_state = "hurt"
        self.hero_state_t = 0.36 if heavy else 0.24
        self._hero_lunge = -22.0 if heavy else -12.0
        self.enemy_state = "attack"
        self.enemy_state_t = 0.32
        self._enemy_knock = -24.0
        self._cam_shake = 0.78 if heavy else 0.38

        dmg = 11.0 if heavy else 4.8
        self.hero_hp = max(0.0, self.hero_hp - dmg)
        self._spawn_sparks(7, QColor(255, 70, 90), to_enemy=False, burst=heavy)

        if self.hero_hp <= 0.0 and not self.is_defeat:
            self.is_defeat = True
            self._texts.clear()
            self._spawn_text(
                "DANGER • K.O.!" if not self.hardcore_ko else "YOU LOSE!",
                0.0, -92.0, QColor(255, 80, 100), big=True,
            )
        else:
            self._spawn_text("PUNISH!" if heavy else "HIT!", -48.0, -82.0, QColor(255, 95, 110), big=heavy)

    def on_overdrive(self) -> None:
        self._flash_alpha = 0.72
        self._cam_shake = 0.55
        self._spawn_sparks(12, QColor(255, 225, 65), to_enemy=False, burst=True)
        self._spawn_text("RAGE ART ×2!", 0.0, -96.0, QColor(255, 225, 65), big=True)

    def update(
        self,
        pos: float,
        dt: float,
        is_holding: bool = False,
        overdrive: bool = False,
        paused: bool = False,
        p1_rapping: bool = False,
    ) -> None:
        if paused:
            return
        if self._intro_t > 0.0:
            self._intro_t = max(0.0, self._intro_t - dt)

        if p1_rapping and not self.is_victory:
            self._tag_assist_glow = min(1.0, self._tag_assist_glow + dt * 3.0)
            self.hero_hp = min(self.hero_max_hp, self.hero_hp + dt * 2.2)
        else:
            self._tag_assist_glow = max(0.0, self._tag_assist_glow - dt * 2.0)

        if self.hero_state in ("attack", "hurt"):
            self.hero_state_t -= dt
            if self.hero_state_t <= 0.0:
                self.hero_state = "victory" if self.is_victory else "idle"

        if self.enemy_state in ("attack", "hurt"):
            self.enemy_state_t -= dt
            if self.enemy_state_t <= 0.0:
                self.enemy_state = "dead" if self.is_victory else "idle"

        if self.enemy_state == "dead":
            self._enemy_knock_y += self._enemy_knock_vy * dt
            self._enemy_knock_vy += 650.0 * dt
            if self._enemy_knock_y > 0.0:
                self._enemy_knock_y = 0.0
                self._enemy_knock_vy = 0.0
        else:
            self._enemy_knock *= max(0.0, 1.0 - dt * 10.0)

        self._hero_lunge *= max(0.0, 1.0 - dt * 10.5)
        self._hit_arc_t = max(0.0, self._hit_arc_t - dt)
        self._cam_shake = max(0.0, self._cam_shake - dt * 2.8)
        self._flash_alpha = max(0.0, self._flash_alpha - dt * 2.2)

        if (is_holding or overdrive) and len(self._sparks) < 10 and self._rand() < dt * 14.0:
            self._spawn_sparks(1, QColor(255, 225, 70) if overdrive else QColor(76, 232, 255), to_enemy=False)

        alive_sp: list[_FightSpark] = []
        for sp in self._sparks:
            sp.life += dt
            if sp.life < sp.max_life:
                sp.x += sp.vx * dt
                sp.y += sp.vy * dt
                sp.vy += 260.0 * dt
                alive_sp.append(sp)
        self._sparks = alive_sp[-16:]

        alive_tx: list[_FightText] = []
        for ct in self._texts:
            ct.life += dt
            if ct.life < ct.max_life:
                ct.y -= 26.0 * dt
                alive_tx.append(ct)
        self._texts = alive_tx[-3:]

    def _spawn_sparks(self, count: int, color: QColor, to_enemy: bool = True, burst: bool = False) -> None:
        bx = 44.0 if to_enemy else -44.0
        by = -48.0
        for _ in range(count):
            ang = self._rand() * 6.283
            spd = (95.0 + self._rand() * 145.0) if burst else (55.0 + self._rand() * 90.0)
            self._sparks.append(
                _FightSpark(
                    x=bx + (self._rand() - 0.5) * 18.0,
                    y=by + (self._rand() - 0.5) * 22.0,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 50.0,
                    size=2.5 + self._rand() * 2.8,
                    life=0.0,
                    max_life=0.32 + self._rand() * 0.22,
                    color=color,
                )
            )
        if len(self._sparks) > 16:
            self._sparks = self._sparks[-16:]

    def _spawn_text(self, text: str, x: float, y: float, color: QColor, big: bool = False) -> None:
        for ct in self._texts:
            if abs(ct.x - x) < 110.0 and abs(ct.y - y) < 30.0:
                ct.y -= 30.0
        self._texts.append(_FightText(text=text, x=x, y=y, life=0.0, max_life=0.80, color=color, big=big))
        if len(self._texts) > 3:
            self._texts = self._texts[-3:]

    # ── Кэширование арены и масштабированных спрайтов ─────────────────────────
    def _ensure_scaled(self, w: int, h: int) -> None:
        sz = (max(120, int(w)), max(100, int(h)))
        if self._cache_sz == sz:
            return
        self._cache_sz = sz
        tw, th = sz

        pm = QPixmap(tw, th)
        p = QPainter(pm)
        if self._raw_bg is not None:
            scaled = self._raw_bg.scaled(
                tw, th,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            ox = (scaled.width() - tw) // 2
            oy = (scaled.height() - th) // 2
            p.drawPixmap(0, 0, scaled, ox, oy, tw, th)
        else:
            bg = QLinearGradient(0, 0, 0, th)
            bg.setColorAt(0.0, QColor(12, 10, 28))
            bg.setColorAt(0.62, QColor(24, 18, 48))
            bg.setColorAt(1.0, QColor(10, 14, 30))
            p.fillRect(0, 0, tw, th, QBrush(bg))
            p.setPen(Qt.PenStyle.NoPen)
            ac = self.accent_col
            p.setBrush(QColor(ac.red(), ac.green(), ac.blue(), 38))
            p.drawPolygon(QPolygonF([QPointF(tw * 0.18, 0), QPointF(tw * 0.04, th), QPointF(tw * 0.36, th)]))
            p.drawPolygon(QPolygonF([QPointF(tw * 0.82, 0), QPointF(tw * 0.64, th), QPointF(tw * 0.96, th)]))
            floor_y = int(th * 0.72)
            p.fillRect(0, floor_y, tw, th - floor_y, QColor(16, 20, 38))
            p.setPen(QPen(QColor(ac.red(), ac.green(), ac.blue(), 110), 2))
            p.drawLine(0, floor_y, tw, floor_y)
            p.setPen(QPen(QColor(ac.red(), ac.green(), ac.blue(), 45), 1))
            for k in range(1, 5):
                gy = floor_y + int((th - floor_y) * (k / 5.0))
                p.drawLine(0, gy, tw, gy)
            for k in range(-4, 5):
                p.drawLine(int(tw * 0.5 + k * tw * 0.09), floor_y, int(tw * 0.5 + k * tw * 0.22), th)

        # Затемнение верха под Tekken HUD
        top_g = QLinearGradient(0, 0, 0, 52)
        top_g.setColorAt(0.0, QColor(6, 9, 20, 225))
        top_g.setColorAt(1.0, QColor(6, 9, 20, 0))
        p.fillRect(0, 0, tw, 52, QBrush(top_g))
        p.end()
        self._bg_pm = pm

        hero_h = int(th * 0.58)
        enemy_h = int(th * (0.68 if self.is_boss else 0.56))
        self._hero_pm = {
            k: sp.scaledToHeight(
                max(24, int(hero_h * 1.12) if k == "victory" else hero_h),
                Qt.TransformationMode.SmoothTransformation,
            )
            for k, sp in self._raw_hero.items()
        }
        self._enemy_pm = {
            k: sp.scaledToHeight(
                max(24, int(enemy_h * 0.39) if k == "dead" else enemy_h),
                Qt.TransformationMode.SmoothTransformation,
            )
            for k, sp in self._raw_enemy.items()
        }

    # ── Главный рендер Tekken 1-на-1 ──────────────────────────────────────────
    def paint(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        h: int,
        pulse: float,
        sab: float,
        now: float,
        overdrive: bool = False,
        is_holding: bool = False,
    ) -> None:
        if w < 120 or h < 90:
            return
        self._ensure_scaled(w, h)

        painter.save()
        painter.setClipRect(QRectF(x0 + 2, y0 + 2, w - 4, h - 4))

        sx = math.sin(now * 62.0) * 6.5 * self._cam_shake if self._cam_shake > 0.01 else 0.0
        sy = math.cos(now * 51.0) * 4.5 * self._cam_shake if self._cam_shake > 0.01 else 0.0

        if self._bg_pm is not None:
            painter.drawPixmap(int(x0 + sx), int(y0 + sy), self._bg_pm)

        scale = max(0.56, min(1.35, min(w / 460.0, h / 210.0)))
        ground_y = y0 + h * 0.90 + sy
        cx = x0 + w * 0.50 + sx
        sep = min(135.0, w * 0.19)
        hero_x = cx - sep + self._hero_lunge * scale
        enemy_x = cx + sep + self._enemy_knock * scale
        enemy_y = ground_y + self._enemy_knock_y * scale

        self._draw_enemy(painter, enemy_x, enemy_y, scale, now, pulse)
        self._draw_hero(painter, hero_x, ground_y, scale, now, pulse, overdrive, is_holding)

        if self._hit_arc_t > 0.01:
            self._draw_hit_arc(painter, hero_x + 42.0 * scale, ground_y - 52.0 * scale, scale)

        painter.setPen(Qt.PenStyle.NoPen)
        for sp in self._sparks:
            a = max(0, min(255, int((1.0 - sp.life / sp.max_life) * 255)))
            painter.setBrush(QColor(sp.color.red(), sp.color.green(), sp.color.blue(), a))
            painter.drawEllipse(QPointF(cx + sp.x * scale, ground_y + sp.y * scale), sp.size * scale, sp.size * scale)

        for ct in self._texts:
            a = max(0, min(255, int((1.0 - ct.life / ct.max_life) * 255)))
            painter.setFont(self._f_banner if ct.big else self._f_hit)
            tx = cx + ct.x * scale
            ty = max(float(y0 + 58), min(float(y0 + h - 42), ground_y + ct.y * scale))
            painter.setPen(QColor(0, 0, 0, int(a * 0.85)))
            painter.drawText(QRectF(tx - 139, ty - 17, 280, 36), Qt.AlignmentFlag.AlignCenter, ct.text)
            painter.setPen(QColor(ct.color.red(), ct.color.green(), ct.color.blue(), a))
            painter.drawText(QRectF(tx - 140, ty - 18, 280, 36), Qt.AlignmentFlag.AlignCenter, ct.text)

        if self._intro_t > 0.01:
            txt = "FIGHT!!" if self._intro_t < 0.85 else f"ЭТАЖ {self.floor_num}/{self.total_floors} • VS {self.enemy_name[:18]}"
            painter.setFont(self._f_banner if self._intro_t < 0.85 else self._f_hit)
            painter.setPen(QColor(0, 0, 0, 215))
            painter.drawText(QRectF(x0 + 2, y0 + h * 0.42 + 2, w, 34), Qt.AlignmentFlag.AlignCenter, txt)
            painter.setPen(QColor(255, 224, 65))
            painter.drawText(QRectF(x0, y0 + h * 0.42, w, 34), Qt.AlignmentFlag.AlignCenter, txt)

        if self._flash_alpha > 0.02:
            painter.fillRect(QRectF(x0, y0, w, h), QColor(255, 235, 140, int(self._flash_alpha * 100)))

        self._draw_tekken_hud(painter, x0, y0, w, overdrive)
        painter.restore()

    def _draw_hero(
        self, painter: QPainter, x: float, y: float, s: float, now: float, pulse: float, overdrive: bool, is_holding: bool
    ) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        if overdrive or is_holding or self._tag_assist_glow > 0.25:
            col = (
                QColor(255, 217, 61, 140)
                if overdrive
                else (QColor(45, 240, 140, 115) if self._tag_assist_glow > 0.25 else QColor(76, 232, 255, 115))
            )
            painter.setBrush(col)
            painter.drawEllipse(QPointF(x, y), 42 * s, 11 * s)
        painter.setBrush(QColor(6, 10, 20, 165))
        painter.drawEllipse(QPointF(x, y), 28 * s, 7 * s)

        if self.hero_state == "attack":
            key = self.MOVE_KEYS[self.hero_move]
        elif self.hero_state == "hurt":
            key = "hurt"
        elif self.hero_state == "victory":
            key = "victory"
        else:
            key = "idle"

        pm = self._hero_pm.get(key) or self._hero_pm.get("idle")
        if pm is None:
            painter.setBrush(QColor(76, 232, 255))
            painter.drawRoundedRect(QRectF(x - 16 * s, y - 74 * s, 32 * s, 72 * s), 8, 8)
            return
        bob = abs(math.sin(now * 5.2)) * 2.5 * s + pulse * 2.0 * s
        x_off = (16.0 * s) if key in ("front_kick", "back_kick", "cross") else 0.0
        painter.drawPixmap(int(x - pm.width() * 0.48 + x_off), int(y - pm.height() + 4 * s - bob), pm)

    def _draw_enemy(
        self, painter: QPainter, x: float, y: float, s: float, now: float, pulse: float
    ) -> None:
        key = self.enemy_state if self.enemy_state in ("idle", "attack", "hurt", "dead") else "idle"
        pm = self._enemy_pm.get(key) or self._enemy_pm.get("idle")
        shadow_rx = (pm.width() * 0.42) if (pm is not None and self.enemy_state == "dead") else ((38 if self.is_boss else 28) * s)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.is_boss and self.enemy_state != "dead":
            ac = self.accent_col
            painter.setBrush(QColor(ac.red(), ac.green(), ac.blue(), 88))
            painter.drawEllipse(QPointF(x, y), 46 * s, 12 * s)
        painter.setBrush(QColor(6, 10, 20, 165))
        painter.drawEllipse(QPointF(x, y), shadow_rx, 7 * s)

        if pm is None:
            bw = (44 if self.is_boss else 34) * s
            bh = (90 if self.is_boss else 74) * s
            col = self.accent_col if self.enemy_state != "hurt" else QColor(255, 220, 220)
            painter.setPen(QPen(QColor(255, 255, 255, 210), 2))
            painter.setBrush(col)
            if self.enemy_state == "dead":
                painter.drawRoundedRect(QRectF(x - bh * 0.4, y - bw * 0.6, bh * 0.8, bw * 0.6), 8, 8)
            else:
                painter.drawRoundedRect(QRectF(x - bw * 0.5, y - bh, bw, bh), 10, 10)
                painter.setFont(self._f_hud)
                painter.setPen(QColor(10, 14, 24))
                painter.drawText(QRectF(x - bw, y - bh, bw * 2, bh), Qt.AlignmentFlag.AlignCenter, "BOSS" if self.is_boss else "CPU")
            return

        bob = 0.0 if self.enemy_state == "dead" else (abs(math.sin(now * 5.6 + 1.1)) * 2.5 * s + pulse * 1.8 * s)
        x_off = (-18.0 * s) if self.enemy_state == "attack" else 0.0
        painter.drawPixmap(int(x - pm.width() * 0.52 + x_off), int(y - pm.height() + 4 * s - bob), pm)

    def _draw_hit_arc(self, painter: QPainter, x: float, y: float, s: float) -> None:
        frac = min(1.0, self._hit_arc_t / 0.24)
        col = self.MOVE_COLORS[self._hit_arc_move]
        a = int(frac * 235)
        r = (42.0 if self._hit_arc_move == 3 else 25.0) * s
        outer_w = (7.2 if self._hit_arc_move == 3 else 4.2) * s
        arc_rect = QRectF(x - r, y - r, r * 2, r * 2)
        pen = QPen(QColor(col.red(), col.green(), col.blue(), a), outer_w)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(arc_rect, -65 * 16, 130 * 16)
        core = QPen(QColor(255, 255, 255, int(a * 0.82)), max(1.5, outer_w * 0.34))
        core.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(core)
        painter.drawArc(arc_rect, -55 * 16, 110 * 16)

    def _draw_tekken_hud(self, painter: QPainter, x0: int, y0: int, w: int, overdrive: bool) -> None:
        pad = 12
        vs_w = 54
        bar_w = max(70, (w - pad * 2 - vs_w - 16) // 2)
        bar_h = 13
        by = y0 + 23

        h_frac = max(0.0, min(1.0, self.hero_hp / max(1.0, self.hero_max_hp)))
        painter.setFont(self._f_name)
        tag = " • TAG+" if self._tag_assist_glow > 0.25 else ""
        painter.setPen(QColor(255, 224, 65) if overdrive else QColor(76, 232, 255))
        painter.drawText(QRectF(x0 + pad, y0 + 5, bar_w, 16), Qt.AlignmentFlag.AlignLeft, f"HERO{tag}")

        painter.setPen(QPen(QColor(255, 225, 90) if overdrive else QColor(120, 145, 200), 1.5))
        painter.setBrush(QColor(18, 22, 40, 230))
        painter.drawRoundedRect(QRectF(x0 + pad, by, bar_w, bar_h), 4, 4)
        fill_w = max(0.0, (bar_w - 2) * h_frac)
        h_col = QColor(45, 240, 140) if h_frac > 0.45 else (QColor(255, 205, 50) if h_frac > 0.22 else QColor(255, 65, 90))
        if fill_w > 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(h_col)
            painter.drawRoundedRect(QRectF(x0 + pad + 1 + (bar_w - 2 - fill_w), by + 1, fill_w, bar_h - 2), 3, 3)

        cx = x0 + w * 0.5
        painter.setPen(QPen(self.accent_col, 1.5))
        painter.setBrush(QColor(14, 18, 36, 235))
        painter.drawRoundedRect(QRectF(cx - vs_w * 0.5, y0 + 8, vs_w, 29), 7, 7)
        painter.setFont(self._f_hud)
        painter.setPen(QColor(255, 224, 65))
        painter.drawText(QRectF(cx - vs_w * 0.5, y0 + 8, vs_w, 15), Qt.AlignmentFlag.AlignCenter, f"F{self.floor_num}/{self.total_floors}")
        painter.setPen(QColor(235, 240, 255))
        painter.drawText(QRectF(cx - vs_w * 0.5, y0 + 21, vs_w, 15), Qt.AlignmentFlag.AlignCenter, "VS")

        rx = x0 + w - pad - bar_w
        e_frac = max(0.0, min(1.0, self.enemy_hp / max(1.0, self.enemy_max_hp)))
        painter.setFont(self._f_name)
        painter.setPen(QColor(255, 110, 220) if self.is_boss else QColor(255, 150, 175))
        title = f"★ {self.enemy_name[:16]}" if self.is_boss else self.enemy_name[:18]
        painter.drawText(QRectF(rx, y0 + 5, bar_w, 16), Qt.AlignmentFlag.AlignRight, title)

        painter.setPen(QPen(self.accent_col if self.is_boss else QColor(120, 145, 200), 1.5))
        painter.setBrush(QColor(18, 22, 40, 230))
        painter.drawRoundedRect(QRectF(rx, by, bar_w, bar_h), 4, 4)
        efill_w = max(0.0, (bar_w - 2) * e_frac)
        e_col = QColor(220, 60, 255) if self.is_boss else QColor(255, 75, 110)
        if efill_w > 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(e_col)
            painter.drawRoundedRect(QRectF(rx + 1, by + 1, efill_w, bar_h - 2), 3, 3)


# ══════════════════════════════════════════════════════════════════════════════
#  ВКЛАДКА «🗼 БАШНИ» В СТИЛЕ MORTAL KOMBAT (ДЛЯ MainWindow)
# ══════════════════════════════════════════════════════════════════════════════
class TowersPanel(QWidget):
    """Левая колонка — выбор Башни и сплеш-арт; правая — лестница этажей снизу вверх."""

    fight_req = pyqtSignal(dict)
    download_for_floor_req = pyqtSignal(str, int, str)

    def __init__(self, manager: TowerManager, parent=None) -> None:
        super().__init__(parent)
        self.mgr = manager
        self._cur_tower_id: str = self.mgr.towers[0]["id"] if self.mgr.towers else ""
        self._build()
        self.refresh()

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(8)
        hdr = QLabel("▲  БАШНИ (MORTAL KOMBAT)")
        hdr.setStyleSheet("font-size:14px; font-weight:bold; color:#ffd93d;")
        left.addWidget(hdr)

        self.tower_lst = QListWidget()
        self.tower_lst.setFixedWidth(246)
        self.tower_lst.setMaximumHeight(160)
        self.tower_lst.currentRowChanged.connect(self._on_tower_selected)
        left.addWidget(self.tower_lst)

        self.splash_lbl = QLabel()
        self.splash_lbl.setFixedSize(246, 188)
        self.splash_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.splash_lbl.setWordWrap(True)
        self.splash_lbl.setStyleSheet(
            "QLabel { background:#10172f; border:2px solid #2f4070; border-radius:10px; color:#8fa4d8; font-size:12px; padding:10px; }"
        )
        left.addWidget(self.splash_lbl)

        self.hardcore_chk = QCheckBox("× Хардкор МК (0 HP = проигрыш)")
        self.hardcore_chk.setChecked(False)
        left.addWidget(self.hardcore_chk)

        self.free_play_chk = QCheckBox("★ Открыть все этажи")
        self.free_play_chk.setChecked(False)
        self.free_play_chk.toggled.connect(lambda _: self._rebuild_ladder())
        left.addWidget(self.free_play_chk)

        btn_row = QHBoxLayout()
        rst_btn = QPushButton("↻ Сброс")
        rst_btn.clicked.connect(self._reset_current_tower)
        btn_row.addWidget(rst_btn)

        open_json_btn = QPushButton("≡ towers.json")
        open_json_btn.setToolTip("Показать путь к towers.json и перечитать его после правок")
        open_json_btn.clicked.connect(self._reload_config)
        btn_row.addWidget(open_json_btn)
        left.addLayout(btn_row)
        left.addStretch()

        root.addLayout(left)

        right = QVBoxLayout()
        right.setSpacing(8)
        self.ladder_hdr = QLabel("Этажи башни (снизу вверх до Босса)")
        self.ladder_hdr.setStyleSheet("font-size:15px; font-weight:bold; color:#4ce8ff;")
        right.addWidget(self.ladder_hdr)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea { background:#0c1226; border:1px solid #2b3c68; border-radius:10px; }")
        self.ladder_host = QWidget()
        self.ladder_lay = QVBoxLayout(self.ladder_host)
        self.ladder_lay.setContentsMargins(10, 10, 10, 10)
        self.ladder_lay.setSpacing(8)
        self.scroll.setWidget(self.ladder_host)
        right.addWidget(self.scroll, stretch=1)

        root.addLayout(right, stretch=1)

    def refresh(self) -> None:
        self.tower_lst.blockSignals(True)
        try:
            self.tower_lst.clear()
            sel_idx = 0
            for idx, t in enumerate(self.mgr.towers):
                tid = t["id"]
                total = len(t.get("floors", []))
                done = len(self.mgr.cleared_floors(tid))
                mark = "★" if (total > 0 and done >= total) else "▲"
                self.tower_lst.addItem(f"{mark}  {t['name']}  [{done}/{total}]")
                if tid == self._cur_tower_id:
                    sel_idx = idx
            if self.mgr.towers:
                self.tower_lst.setCurrentRow(sel_idx)
                self._cur_tower_id = self.mgr.towers[sel_idx]["id"]
        finally:
            self.tower_lst.blockSignals(False)
        self._rebuild_ladder()

    def _on_tower_selected(self, row: int) -> None:
        if 0 <= row < len(self.mgr.towers):
            self._cur_tower_id = self.mgr.towers[row]["id"]
            self._rebuild_ladder()

    def _update_splash_preview(self, tower: dict) -> None:
        sp_name = str(tower.get("splash_art", ""))
        p = resolve_asset_path(sp_name)
        accent = str(tower.get("accent_color", "#ffd93d"))
        self.splash_lbl.setStyleSheet(
            f"QLabel {{ background:#10172f; border:2px solid {accent}; border-radius:10px; color:#b8c7ef; font-size:12px; padding:8px; }}"
        )
        if p is not None:
            pm = QPixmap(str(p))
            if not pm.isNull():
                self.splash_lbl.setPixmap(
                    pm.scaled(228, 172, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                return
        self.splash_lbl.setPixmap(QPixmap())
        self.splash_lbl.setText(
            f"СПЛЕШ-АРТ ПЛЕЙСХОЛДЕР\n\n"
            f"«{tower.get('name', '')}»\n"
            f"{tower.get('subtitle', '')}\n\n"
            f"Положи картинку:\nassets/towers/{sp_name}.png"
        )

    def _rebuild_ladder(self) -> None:
        while self.ladder_lay.count():
            it = self.ladder_lay.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

        tower = self.mgr.get_tower(self._cur_tower_id)
        if not tower:
            return
        self._update_splash_preview(tower)

        tid = tower["id"]
        floors = sorted(tower.get("floors", []), key=lambda f: int(f.get("floor", 0)), reverse=True)
        total_f = len(floors)
        cleared = self.mgr.cleared_floors(tid)
        free_play = self.free_play_chk.isChecked()
        accent = str(tower.get("accent_color", "#ffd93d"))

        self.ladder_hdr.setText(f"▸  {tower['name']} — {tower.get('subtitle', '')}  (Пройдено {len(cleared)}/{total_f})")

        for fl in floors:
            fnum = int(fl.get("floor", 1))
            is_boss = bool(fl.get("is_boss", fnum == total_f))
            is_done = fnum in cleared
            is_open = self.mgr.is_floor_unlocked(tid, fnum, free_play=free_play)
            tpath = str(fl.get("track_path", "") or "")
            has_track = bool(tpath and Path(tpath).exists())
            diff_k = str(fl.get("difficulty", "normal"))

            card = QFrame()
            border_c = "#ffd93d" if is_boss else (accent if is_open else "#253052")
            bg_c = "#1a1733" if is_boss else ("#141d3a" if is_open else "#0f152a")
            card.setStyleSheet(
                f"QFrame {{ background:{bg_c}; border:2px solid {border_c}; border-radius:10px; padding:6px; }}"
            )
            hl = QHBoxLayout(card)
            hl.setContentsMargins(6, 6, 6, 6)
            hl.setSpacing(10)

            av = QLabel()
            av.setFixedSize(54, 54)
            av.setAlignment(Qt.AlignmentFlag.AlignCenter)
            av.setStyleSheet("border:1px solid #354575; border-radius:8px; background:#0b1022; font-size:18px; color:#ffd93d;")
            sp_p = resolve_asset_path(str(fl.get("enemy_splash", ""))) or resolve_asset_path(str(fl.get("enemy_sprite", "")))
            if sp_p is not None:
                pm = QPixmap(str(sp_p))
                if not pm.isNull():
                    av.setPixmap(pm.scaled(50, 50, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                else:
                    av.setText("★" if is_boss else "VS")
            else:
                av.setText("★" if is_boss else "VS")
            hl.addWidget(av)

            info_l = QVBoxLayout()
            info_l.setSpacing(4)
            st_icon = "✓ ПРОЙДЕН" if is_done else ("▶ ОТКРЫТ" if is_open else "ЗАКРЫТ")
            top_txt = f"ЭТАЖ {fnum}  •  {fl.get('enemy_name', 'ВРАГ')}   [{st_icon}]"
            t_lbl = QLabel(top_txt)
            t_lbl.setStyleSheet(
                f"font-size:13px; font-weight:bold; color:{'#ffd93d' if is_boss else '#eef3ff'}; border:none;"
            )
            info_l.addWidget(t_lbl)

            tr_name = Path(tpath).stem if has_track else (fl.get("track_query") or "Трек не привязан")
            sub_lbl = QLabel(f"♪ {tr_name[:42]}  |  {fl.get('enemy_sprite', '')}")
            sub_lbl.setStyleSheet(f"font-size:11px; color:{'#2df08a' if has_track else '#ff9f6e'}; border:none;")
            info_l.addWidget(sub_lbl)

            # Компактный второй ряд управления — ноль горизонтального скролла даже на 1120px!
            ctrl_row = QHBoxLayout()
            ctrl_row.setSpacing(6)
            dcb = QComboBox()
            dkeys = list(DIFFICULTIES.keys())
            for dk in dkeys:
                dcb.addItem(DIFFICULTIES[dk].label, dk)
            if diff_k in dkeys:
                dcb.setCurrentIndex(dkeys.index(diff_k))
            dcb.setFixedWidth(142)
            dcb.currentIndexChanged.connect(
                lambda _i, c=dcb, tn=tid, fn=fnum: self.mgr.set_floor_difficulty(tn, fn, str(c.currentData()))
            )
            ctrl_row.addWidget(dcb)

            pick_b = QPushButton("+ MP3")
            pick_b.setToolTip("Выбрать локальный аудиофайл для этого этажа")
            pick_b.clicked.connect(lambda _=False, tn=tid, fn=fnum: self._pick_floor_file(tn, fn))
            ctrl_row.addWidget(pick_b)

            yt_b = QPushButton("↓ YT")
            yt_b.setToolTip("Скачать трек с YouTube сразу на этот этаж")
            yt_b.clicked.connect(lambda _=False, tn=tid, fn=fnum, q=str(fl.get("track_query", "")): self._ask_yt_for_floor(tn, fn, q))
            ctrl_row.addWidget(yt_b)
            ctrl_row.addStretch()
            info_l.addLayout(ctrl_row)

            hl.addLayout(info_l, stretch=1)

            fight_b = QPushButton("▶ В БОЙ")
            fight_b.setEnabled(is_open and has_track)
            fight_b.setMinimumWidth(92)
            fight_b.setStyleSheet(
                "QPushButton { background:#2df08a; color:#081218; border-color:#2df08a; font-weight:bold; padding:9px 14px; }"
                "QPushButton:hover { background:#ffd93d; border-color:#ffd93d; }"
                "QPushButton:disabled { background:#18203a; color:#55638c; border-color:#243055; }"
            )
            fight_b.clicked.connect(lambda _=False, tw=tower, f=fl: self._emit_fight(tw, f))
            hl.addWidget(fight_b, alignment=Qt.AlignmentFlag.AlignVCenter)

            self.ladder_lay.addWidget(card)

        self.ladder_lay.addStretch()

    def _pick_floor_file(self, tower_id: str, floor_num: int) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Выбрать трек для этажа {floor_num}",
            str(Path.home() / "Karaoke" / "Downloads"),
            "Аудио (*.mp3 *.wav *.flac *.ogg *.m4a *.opus *.webm)",
        )
        if path:
            self.mgr.set_floor_track(tower_id, floor_num, path)
            self._rebuild_ladder()

    def _ask_yt_for_floor(self, tower_id: str, floor_num: int, default_q: str) -> None:
        q, ok = QInputDialog.getText(
            self,
            f"Скачать трек на этаж {floor_num}",
            "Вставь ссылку YouTube или название трека:",
            text=default_q,
        )
        if ok and q.strip():
            self.download_for_floor_req.emit(tower_id, floor_num, q.strip())

    def _emit_fight(self, tower: dict, fl: dict) -> None:
        ctx = {
            "tower_id": tower["id"],
            "tower_name": tower["name"],
            "arena_bg": tower.get("arena_bg", ""),
            "accent_color": tower.get("accent_color", "#ffd93d"),
            "floor": int(fl["floor"]),
            "total_floors": len(tower.get("floors", [])),
            "enemy_name": fl.get("enemy_name", "ВРАГ"),
            "enemy_sprite": fl.get("enemy_sprite", ""),
            "difficulty": fl.get("difficulty", "normal"),
            "density": float(fl.get("density", 1.0)),
            "is_boss": bool(fl.get("is_boss", False)),
            "track_path": fl.get("track_path", ""),
            "hardcore_ko": self.hardcore_chk.isChecked(),
        }
        self.fight_req.emit(ctx)

    def _reset_current_tower(self) -> None:
        if not self._cur_tower_id:
            return
        if (
            QMessageBox.question(
                self,
                "Сброс прогресса",
                "Сбросить пройденные этажи этой башни?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.mgr.reset_tower_progress(self._cur_tower_id)
            self.refresh()

    def _reload_config(self) -> None:
        self.mgr.load()
        self.refresh()
        QMessageBox.information(
            self,
            "towers.json обновлён",
            f"Конфиг перечитан из:\n{self.mgr.config_path}\n\n"
            "Сплеш-арты и спрайты складывай в:\n"
            f"{self.mgr.config_path.parent / 'assets' / 'towers'}",
        )
