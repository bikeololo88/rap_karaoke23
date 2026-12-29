"""
street_brawler.py — 2D beat-'em-up в стиле Streets of Rage 4 на PNG-спрайтах.

Поддерживает файлы в ./assets/brawler/:
  bg_street.(jpeg|jpg|png|webp) — фон зимней улицы (зеркальная бесшовная склейка)
  shish.(png|jpg|webp)          — 4x2 лист героя: idle, walk, jab, cross, front_kick, back_kick, hurt, victory
  (или опционально пара 2x2: hero_1 = idle/cross/front_kick/back_kick, hero_2 = walk/jab/hurt/victory)
  goblin.(png|jpg|webp)         — 2x2: idle, attack, hurt, dead (+ авто-перекраска в зелёного гоблина)
  boss.(png|jpg|webp)           — 2x2: idle, attack, hurt, dead
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QTransform,
)
from scipy.ndimage import label as cc_label


@dataclass
class GoblinEnemy:
    id: int
    world_x: float
    max_hp: float
    hp: float
    kind: str = "purple"       # "purple" | "green" | "boss"
    lane_y: float = 0.0        # глубина улицы: -1.0 (верх/бордюр) .. +1.0 (низ/передний план)
    state: str = "idle"        # idle | hurt | attack | dead | gone
    state_t: float = 0.0
    knock_x: float = 0.0
    knock_y: float = 0.0
    knock_vx: float = 0.0
    knock_vy: float = 0.0
    dead_timer: float = 0.0


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    life: float
    max_life: float
    color: QColor


@dataclass
class CombatText:
    text: str
    x: float
    y: float
    life: float
    max_life: float
    color: QColor
    big: bool = False


# ══════════════════════════════════════════════════════════════════════════════
#  ЗАГРУЗЧИК И АВТОНАРЕЗКА СПРАЙТОВ (КЭШИРУЕТСЯ НА ПРОЦЕСС)
# ══════════════════════════════════════════════════════════════════════════════
_RAW_CACHE: dict[str, dict] = {}


def _find_asset(assets_dir: Path, stem: str) -> Optional[Path]:
    for ext in (".png", ".jpeg", ".jpg", ".webp"):
        p = assets_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _qimage_to_rgba(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = conv.width(), conv.height()
    ptr = conv.bits()
    ptr.setsize(h * w * 4)
    return np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4)).copy()


def _rgba_to_qpixmap(arr: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def _strip_outer_white_bg(rgba: np.ndarray) -> np.ndarray:
    """
    Убирает ТОЛЬКО внешний белый/светлый фон, связанный с краями кадра.
    Если альфа-канал уже прозрачный по углам — возвращает без изменений.
    """
    h, w, _ = rgba.shape
    corners_a = (int(rgba[0, 0, 3]), int(rgba[0, w - 1, 3]), int(rgba[h - 1, 0, 3]), int(rgba[h - 1, w - 1, 3]))
    if min(corners_a) < 20:
        return rgba

    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.int16)
    near_white = (rgb[:, :, 0] >= 232) & (rgb[:, :, 1] >= 232) & (rgb[:, :, 2] >= 232)
    labeled, _ = cc_label(near_white)

    border_labels = set()
    border_labels.update(np.unique(labeled[0, :]).tolist())
    border_labels.update(np.unique(labeled[-1, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0]).tolist())
    border_labels.update(np.unique(labeled[:, -1]).tolist())
    border_labels.discard(0)

    if border_labels:
        bg_mask = np.isin(labeled, list(border_labels))
        out[bg_mask, 3] = 0
        pad = np.pad(bg_mask, 1, mode="constant", constant_values=True)
        near_bg = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        halo = (~bg_mask) & near_bg & (rgb[:, :, 0] > 205) & (rgb[:, :, 1] > 205) & (rgb[:, :, 2] > 205)
        out[halo, 3] = 0
    return out


def _trim_alpha(rgba: np.ndarray, pad: int = 2) -> np.ndarray:
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(xs) == 0:
        return rgba
    h, w, _ = rgba.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    return rgba[y0:y1, x0:x1]


def _tint_purple_to_green(rgba: np.ndarray) -> np.ndarray:
    """Перекрашивает фиолетовую кожу гоблина в токсично-зелёную, не трогая красный колпак и чёрный балахон."""
    out = rgba.copy()
    r = out[:, :, 0].astype(np.float32)
    g = out[:, :, 1].astype(np.float32)
    b = out[:, :, 2].astype(np.float32)
    a = out[:, :, 3]
    is_purple = (a > 20) & (b > g + 16) & (r > g + 8) & (b > 95) & (r < b + 55)
    out[is_purple, 0] = np.clip(g[is_purple] * 0.90 + 28, 0, 255).astype(np.uint8)
    out[is_purple, 1] = np.clip(b[is_purple] * 1.06 + 18, 0, 255).astype(np.uint8)
    out[is_purple, 2] = np.clip(g[is_purple] * 0.42, 0, 255).astype(np.uint8)
    return out


def _find_best_split(proj: np.ndarray, est: int, radius: int) -> int:
    """Ищет середину самой широкой пустой полосы рядом с ожидаемой границей ячейки."""
    n = len(proj)
    lo = max(1, est - radius)
    hi = min(n - 1, est + radius)
    if hi <= lo:
        return est
    window = proj[lo:hi]
    if window[est - lo] == 0:
        # Уже внутри пустой полосы — берём центр непрерывного нулевого промежутка
        l_idx = est - lo
        while l_idx > 0 and window[l_idx - 1] == 0:
            l_idx -= 1
        r_idx = est - lo
        while r_idx < len(window) - 1 and window[r_idx + 1] == 0:
            r_idx += 1
        return lo + (l_idx + r_idx) // 2

    # Иначе ищем ближайший непустой нулевой отрезок (важно для замаха когтей/удара за середину листа!)
    zeros = np.where(window == 0)[0]
    if len(zeros) > 0:
        # Разбиваем на непрерывные сегменты и выбираем самый широкий, при равенстве — ближайший к est
        best_mid = est
        best_score = (-1, -10**9)
        seg_start = int(zeros[0])
        prev = seg_start
        for z in zeros[1:].tolist() + [10**9]:
            if z != prev + 1:
                width = prev - seg_start + 1
                mid = lo + (seg_start + prev) // 2
                score = (width, -abs(mid - est))
                if score > best_score:
                    best_score = score
                    best_mid = mid
                seg_start = z
            prev = z
        return best_mid
    return lo + int(np.argmin(window))


def _slice_grid_sheet(
    path: Path,
    cols: int,
    rows: int,
    keys: tuple[str, ...],
    flip_keys: tuple[str, ...] = (),
    green_tint: bool = False,
) -> dict[str, QPixmap]:
    img = QImage(str(path))
    if img.isNull():
        return {}
    full = _qimage_to_rgba(img)
    full = _strip_outer_white_bg(full)
    h, w, _ = full.shape
    opaque = (full[:, :, 3] > 20)

    # Горизонтальные границы строк (по пустым строкам альфы)
    row_proj = opaque.sum(axis=1)
    row_cuts = [0]
    for r in range(1, rows):
        est_y = (r * h) // rows
        row_cuts.append(_find_best_split(row_proj, est_y, max(80, h // (rows * 6))))
    row_cuts.append(h)

    out: dict[str, QPixmap] = {}
    idx = 0
    for r in range(rows):
        y0, y1 = row_cuts[r], row_cuts[r + 1]
        col_proj = opaque[y0:y1, :].sum(axis=0)
        col_cuts = [0]
        for c in range(1, cols):
            est_x = (c * w) // cols
            col_cuts.append(_find_best_split(col_proj, est_x, max(90, w // (cols * 5))))
        col_cuts.append(w)

        for c in range(cols):
            if idx >= len(keys):
                break
            k = keys[idx]
            idx += 1
            x0, x1 = col_cuts[c], col_cuts[c + 1]
            cell = _trim_alpha(full[y0:y1, x0:x1])
            if green_tint:
                cell = _tint_purple_to_green(cell)
            pm = _rgba_to_qpixmap(cell)
            if k in flip_keys:
                pm = pm.transformed(QTransform().scale(-1.0, 1.0), Qt.TransformationMode.SmoothTransformation)
            out[k] = pm
    return out


class SpriteAtlas:
    """Хранит исходные спрайты (кэш на процесс) и масштабирует QPixmap под текущую высоту сцены."""

    def __init__(self, assets_dir: Optional[Path] = None) -> None:
        self.assets_dir = assets_dir or (Path(__file__).resolve().parent / "assets" / "brawler")
        self.raw_bg: Optional[QPixmap] = None
        self.raw_hero: dict[str, QPixmap] = {}
        self.raw_goblin: dict[str, QPixmap] = {}
        self.raw_goblin_green: dict[str, QPixmap] = {}
        self.raw_boss: dict[str, QPixmap] = {}

        self._cache_h: int = 0
        self.bg_tile: Optional[QPixmap] = None
        self.hero: dict[str, QPixmap] = {}
        self.goblin: dict[str, QPixmap] = {}
        self.goblin_green: dict[str, QPixmap] = {}
        self.boss: dict[str, QPixmap] = {}

        self._load_raw()

    def _load_raw(self) -> None:
        if not self.assets_dir.exists():
            return
        cache_key = str(self.assets_dir.resolve())
        cached = _RAW_CACHE.get(cache_key)
        if cached is not None:
            self.raw_bg = cached["bg"]
            self.raw_hero = cached["hero"]
            self.raw_goblin = cached["goblin"]
            self.raw_goblin_green = cached["goblin_green"]
            self.raw_boss = cached["boss"]
            return

        p_bg = _find_asset(self.assets_dir, "bg_street") or _find_asset(self.assets_dir, "stage")
        if p_bg:
            pm = QPixmap(str(p_bg))
            if not pm.isNull():
                self.raw_bg = pm

        # Предпочитаем единый 4x2 лист shish.png (все 8 поз героя), с фолбэком на пару 2x2 hero_1/hero_2
        p_shish = _find_asset(self.assets_dir, "shish")
        if p_shish:
            self.raw_hero.update(
                _slice_grid_sheet(
                    p_shish,
                    4,
                    2,
                    ("idle", "walk", "jab", "cross", "front_kick", "back_kick", "hurt", "victory"),
                )
            )
        else:
            p_h1 = _find_asset(self.assets_dir, "hero_1")
            if p_h1:
                self.raw_hero.update(_slice_grid_sheet(p_h1, 2, 2, ("idle", "cross", "front_kick", "back_kick")))
            p_h2 = _find_asset(self.assets_dir, "hero_2")
            if p_h2:
                self.raw_hero.update(_slice_grid_sheet(p_h2, 2, 2, ("walk", "jab", "hurt", "victory")))

        p_gob = _find_asset(self.assets_dir, "goblin")
        if p_gob:
            self.raw_goblin = _slice_grid_sheet(p_gob, 2, 2, ("idle", "attack", "hurt", "dead"), flip_keys=("hurt",))
            self.raw_goblin_green = _slice_grid_sheet(
                p_gob, 2, 2, ("idle", "attack", "hurt", "dead"), flip_keys=("hurt",), green_tint=True
            )

        p_boss = _find_asset(self.assets_dir, "boss")
        if p_boss:
            self.raw_boss = _slice_grid_sheet(p_boss, 2, 2, ("idle", "attack", "hurt", "dead"), flip_keys=("hurt",))

        _RAW_CACHE[cache_key] = {
            "bg": self.raw_bg,
            "hero": self.raw_hero,
            "goblin": self.raw_goblin,
            "goblin_green": self.raw_goblin_green,
            "boss": self.raw_boss,
        }

    def ensure_scaled(self, scene_h: int) -> None:
        target_h = max(110, int(scene_h))
        if self._cache_h == target_h:
            return
        self._cache_h = target_h

        # Бесшовная склейка фона (оригинал + зеркальная копия = ноль шва при бесконечном скролле)
        if self.raw_bg is not None:
            one = self.raw_bg.scaledToHeight(target_h, Qt.TransformationMode.SmoothTransformation)
            mir = one.transformed(QTransform().scale(-1.0, 1.0), Qt.TransformationMode.SmoothTransformation)
            pair = QPixmap(one.width() * 2, target_h)
            p = QPainter(pair)
            p.drawPixmap(0, 0, one)
            p.drawPixmap(one.width(), 0, mir)
            p.end()
            self.bg_tile = pair

        def _scale_map(
            src: dict[str, QPixmap],
            h_stand: int,
            h_dead: int,
            overrides: Optional[dict[str, int]] = None,
        ) -> dict[str, QPixmap]:
            res: dict[str, QPixmap] = {}
            for k, pm in src.items():
                if overrides and k in overrides:
                    hh = overrides[k]
                elif k == "dead":
                    hh = h_dead
                else:
                    hh = h_stand
                res[k] = pm.scaledToHeight(max(24, hh), Qt.TransformationMode.SmoothTransformation)
            return res

        hero_h = int(target_h * 0.56)
        gob_h = int(target_h * 0.50)
        boss_h = int(target_h * 0.65)

        # victory выше из-за поднятой руки — чуть увеличиваем, чтобы корпус совпадал с idle/walk
        self.hero = _scale_map(self.raw_hero, hero_h, int(hero_h * 0.45), overrides={"victory": int(hero_h * 1.12)})
        self.goblin = _scale_map(self.raw_goblin, gob_h, int(gob_h * 0.36))
        self.goblin_green = _scale_map(self.raw_goblin_green, gob_h, int(gob_h * 0.36))
        self.boss = _scale_map(self.raw_boss, boss_h, int(boss_h * 0.38))


# ══════════════════════════════════════════════════════════════════════════════
#  ОСНОВНОЙ ДВИЖОК STREETS OF RAGE
# ══════════════════════════════════════════════════════════════════════════════
class StreetBrawler:
    """Лёгкий мини-движок Streets of Rage на спрайтах, привязанный к треку и ритм-событиям."""

    LEVEL_LEN = 3200.0
    BOSS_START_FRAC = 0.82
    Y_LANES = (0.0, -0.95, 0.85, -0.48, 0.48)

    MOVE_KEYS = ("jab", "cross", "front_kick", "back_kick")
    MOVE_COLORS = (
        QColor(76, 232, 255),   # ледяной голубой
        QColor(255, 75, 130),   # малиновый
        QColor(45, 240, 140),   # изумрудный
        QColor(255, 217, 61),   # золотой FINAL HIT!
    )

    def __init__(self, assets_dir: Optional[Path] = None) -> None:
        self.atlas = SpriteAtlas(assets_dir=assets_dir)
        self._notes_ref: list = []
        self._duration = 180.0
        self._diff_key = "normal"

        self.enemies: list[GoblinEnemy] = []
        self.boss: Optional[GoblinEnemy] = None
        self.level_len: float = self.LEVEL_LEN
        self._next_mob_id: int = 0
        self._reinforce_hp: float = 5.0
        self.hero_world_x: float = 0.0
        self.hero_lane_y: float = 0.0
        self.hero_hp: float = 100.0
        self.hero_max_hp: float = 100.0
        self.hero_state: str = "walk"    # walk | attack | hurt | victory
        self.hero_state_t: float = 0.0
        self.hero_move: int = 0          # 0..3
        self.combo_step: int = 0
        self.hero_hits_combo: int = 0
        self.ko_count: int = 0
        self.boss_defeated: bool = False
        self.stage_clear_t: float = 0.0
        self._walk_phase: float = 0.0
        self._cam_shake: float = 0.0
        self._flash_alpha: float = 0.0
        self._hit_arc_t: float = 0.0
        self._hit_arc_move: int = 0
        self._hero_lunge: float = 0.0

        self._sparks: list[Spark] = []
        self._texts: list[CombatText] = []
        self._rng_state: int = 20261229

        self._f_hud = QFont("DejaVu Sans", 9, QFont.Weight.Bold)
        self._f_hit = QFont("DejaVu Sans", 12, QFont.Weight.Bold)
        self._f_big = QFont("DejaVu Sans", 16, QFont.Weight.Bold)

    def _rand(self) -> float:
        self._rng_state = (1664525 * self._rng_state + 1013904223) & 0xFFFFFFFF
        return self._rng_state / 4294967296.0

    def build_level(self, notes: list, duration: float, diff_key: str = "normal") -> None:
        self._notes_ref = list(notes or [])
        self._duration = max(10.0, float(duration or 180.0))
        self._diff_key = diff_key
        self.reset()

    def reset(self) -> None:
        self.enemies.clear()
        self.boss = None
        self.hero_world_x = 0.0
        self.hero_lane_y = 0.0
        self.hero_hp = 100.0
        self.hero_state = "walk"
        self.hero_state_t = 0.0
        self.hero_move = 0
        self.combo_step = 0
        self.hero_hits_combo = 0
        self.ko_count = 0
        self.boss_defeated = False
        self.stage_clear_t = 0.0
        self._walk_phase = 0.0
        self._cam_shake = 0.0
        self._flash_alpha = 0.0
        self._hit_arc_t = 0.0
        self._hero_lunge = 0.0
        self._sparks.clear()
        self._texts.clear()

        # Считаем реальный бюджет урона с учётом аккордов (по 1 удару на ноту), холдов (+финишер) и бонусов
        dur = self._duration
        boss_start_t = dur * self.BOSS_START_FRAC
        street_notes = [n for n in self._notes_ref if float(getattr(n, "time", 0.0)) < boss_start_t]
        boss_notes = [n for n in self._notes_ref if float(getattr(n, "time", 0.0)) >= boss_start_t]

        def _est_dmg(ns: list) -> float:
            total = 0.0
            for n in ns:
                is_ch = getattr(n, "chord_id", -1) != -1
                dur_n = float(getattr(n, "duration", 0.0))
                d = (1.35 + (0.45 if is_ch else 0.0)) * 1.12
                if dur_n >= 0.38:
                    d += 1.85 * 1.12
                total += d
            return total

        street_dmg = _est_dmg(street_notes) if street_notes else max(48.0, boss_start_t * 0.9)
        boss_dmg = _est_dmg(boss_notes) if boss_notes else max(18.0, (dur - boss_start_t) * 0.9)

        base_hp = 4.5 if self._diff_key in ("chill", "easy") else 5.0
        n_mobs = max(8, min(120, int(round((street_dmg * 0.92) / (base_hp + 0.35)))))
        mob_hp_avg = max(base_hp, (street_dmg * 0.90) / max(1, n_mobs))
        self._reinforce_hp = round(mob_hp_avg, 1)

        # Растягиваем длину улицы под число волн, чтобы гоблины не слипались в кучу
        self.level_len = max(self.LEVEL_LEN, n_mobs * 105.0 / 0.71)
        boss_world_x = self.level_len * self.BOSS_START_FRAC

        for i in range(n_mobs):
            frac = 0.07 + (0.71 * (i + 0.5) / n_mobs)
            wx = self.level_len * frac
            is_green = (i % 3 == 2)
            hp = round(mob_hp_avg * (1.18 if is_green else 0.92), 1)
            ly = self.Y_LANES[i % len(self.Y_LANES)]
            self.enemies.append(
                GoblinEnemy(id=i, world_x=wx, max_hp=hp, hp=hp, kind="green" if is_green else "purple", lane_y=ly)
            )
        self._next_mob_id = n_mobs

        boss_hp = float(max(12, int(round(boss_dmg * 0.78))))
        self.boss = GoblinEnemy(id=9999, world_x=boss_world_x + 125.0, max_hp=boss_hp, hp=boss_hp, kind="boss", lane_y=0.0)
        self.enemies.append(self.boss)

    def _active_target(self) -> Optional[GoblinEnemy]:
        boss_arena = self.hero_world_x >= self.level_len * self.BOSS_START_FRAC - 10.0
        if boss_arena:
            if self.boss is not None and self.boss.state not in ("dead", "gone"):
                return self.boss
            return None
        # До финальной арены (82% трека) бьём только рядовых гоблинов — босс не умирает на 35% песни!
        for e in self.enemies:
            if e.kind != "boss" and e.state not in ("dead", "gone"):
                return e
        return None

    def on_hit(
        self,
        lane_idx: int,
        strong: bool = False,
        is_chord: bool = False,
        is_finisher: bool = False,
        overdrive: bool = False,
    ) -> None:
        self.hero_hits_combo += 1
        if is_finisher or is_chord or (self.combo_step == 3):
            move = 3
            self.combo_step = 0
        else:
            move = self.combo_step
            self.combo_step = (self.combo_step + 1) % 4

        self.hero_move = move
        self.hero_state = "attack"
        self.hero_state_t = 0.30 if move == 3 else 0.22
        self._hero_lunge = 26.0 if move == 3 else 15.0
        self._hit_arc_t = 0.24 if move == 3 else 0.16
        self._hit_arc_move = move
        self.hero_hp = min(self.hero_max_hp, self.hero_hp + (1.2 if strong else 0.6))

        target = self._active_target()
        if target is None:
            return

        dmg = 1.0 + (0.30 if strong else 0.0) + (0.55 if move == 3 else 0.0) + (0.45 if is_chord else 0.0)
        if overdrive:
            dmg *= 1.6

        if target.kind != "boss" and target.world_x > self.hero_world_x + 98.0:
            target.world_x = self.hero_world_x + 88.0

        target.hp = max(0.0, target.hp - dmg)
        col = self.MOVE_COLORS[move]
        self._spawn_sparks(10 if move == 3 else 5, col, burst=(move == 3))

        if target.hp <= 0.0:
            target.state = "dead"
            target.dead_timer = 0.0
            target.knock_vx = 250.0 if move == 3 else 185.0
            target.knock_vy = -190.0 if move == 3 else -135.0
            self.ko_count += 1
            self._cam_shake = 0.9 if (target.kind == "boss" or move == 3) else 0.45
            if target.kind == "boss":
                self.boss_defeated = True
                self.hero_state = "victory"
                self.stage_clear_t = 4.0
                self._flash_alpha = 0.85
                self._texts.clear()
                self._spawn_sparks(14, QColor(255, 225, 65), burst=True)
                self._spawn_text("BIG GOBLIN KO!!", 0.0, -96.0, QColor(255, 225, 65), big=True)
            else:
                lbl = "FINAL HIT!" if move == 3 else "KO!"
                self._spawn_text(lbl, 52.0, -86.0, QColor(255, 225, 65), big=(move == 3))
        else:
            target.state = "hurt"
            target.state_t = 0.24
            target.knock_x = 18.0 if move == 3 else 10.0
            if move == 3:
                self._cam_shake = 0.35
                self._spawn_text(f"HIT {self.hero_hits_combo}!", 50.0, -82.0, col, big=False)

    def on_miss(self, heavy: bool = False) -> None:
        self.hero_hits_combo = 0
        self.combo_step = 0
        self.hero_state = "hurt"
        self.hero_state_t = 0.36 if heavy else 0.24
        self._hero_lunge = -18.0 if heavy else -10.0
        self._cam_shake = 0.75 if heavy else 0.35
        self.hero_hp = max(8.0, self.hero_hp - (10.0 if heavy else 4.5))

        target = self._active_target()
        if target is not None:
            target.state = "attack"
            target.state_t = 0.32
            if target.kind != "boss" and target.world_x > self.hero_world_x + 95.0:
                target.world_x = self.hero_world_x + 86.0
        self._spawn_sparks(6, QColor(255, 70, 90), hero_hit=True)
        self._spawn_text("OUCH!" if heavy else "HIT!", -45.0, -84.0, QColor(255, 95, 110), big=heavy)

    def on_overdrive(self) -> None:
        self._flash_alpha = 0.65
        self._cam_shake = 0.55
        self._spawn_sparks(12, QColor(255, 225, 65), burst=True)
        self._spawn_text("RAGE MODE ×2!", 0.0, -98.0, QColor(255, 225, 65), big=True)

    def update(self, pos: float, dt: float, is_holding: bool = False, overdrive: bool = False, paused: bool = False) -> None:
        if paused:
            return
        frac = max(0.0, min(1.0, pos / max(1.0, self._duration)))
        target_x = min(self.level_len * self.BOSS_START_FRAC, frac * self.level_len)
        if target_x > self.hero_world_x:
            step = (target_x - self.hero_world_x) * min(1.0, dt * 6.0)
            self.hero_world_x += step
            self._walk_phase += dt * 8.5
        else:
            self._walk_phase += dt * 3.0

        if self.hero_state in ("attack", "hurt"):
            self.hero_state_t -= dt
            if self.hero_state_t <= 0.0:
                self.hero_state = "victory" if self.boss_defeated else "walk"
        self._hero_lunge *= max(0.0, 1.0 - dt * 11.0)
        self._hit_arc_t = max(0.0, self._hit_arc_t - dt)
        self._cam_shake = max(0.0, self._cam_shake - dt * 2.8)
        self._flash_alpha = max(0.0, self._flash_alpha - dt * 2.2)
        if self.stage_clear_t > 0.0:
            self.stage_clear_t = max(0.0, self.stage_clear_t - dt)

        # На подходе к боссу оставшиеся рядовые гоблины уходят — чистый финал 1v1
        boss_arena = self.hero_world_x >= self.level_len * self.BOSS_START_FRAC - 10.0
        alive_mobs: list[GoblinEnemy] = []
        for e in self.enemies:
            if e.state == "gone":
                continue
            if e.state == "dead":
                e.dead_timer += dt
                e.knock_x += e.knock_vx * dt
                e.knock_y += e.knock_vy * dt
                e.knock_vy += 640.0 * dt
                if e.knock_y > 0.0:
                    e.knock_y = 0.0
                    e.knock_vx *= 0.45
                    e.knock_vy = 0.0
                if e.dead_timer > (3.2 if e.kind == "boss" else 1.25):
                    e.state = "gone"
            else:
                if boss_arena and e.kind != "boss":
                    e.state = "gone"
                    continue
                if e.state in ("hurt", "attack"):
                    e.state_t -= dt
                    if e.state_t <= 0.0:
                        e.state = "idle"
                e.knock_x *= max(0.0, 1.0 - dt * 10.0)
                if e.kind != "boss":
                    alive_mobs.append(e)

        # Герой плавно смещается по Y-глубине улицы на линию текущей цели (как в Streets of Rage)
        active = self._active_target()
        desired_y = active.lane_y if active is not None else 0.0
        self.hero_lane_y += (desired_y - self.hero_lane_y) * min(1.0, dt * 7.5)

        # 2.5D-позиционирование по Y-дорожкам (держим в кадре ~3-5 гоблинов с воздухом между ними):
        # на одной глубине — >= 118, на разных Y-линиях — шахматный строй >= 88
        if alive_mobs:
            alive_mobs.sort(key=lambda m: m.world_x)
            placed: list[GoblinEnemy] = []
            for m in alive_mobs:
                floor_x = self.hero_world_x + 78.0
                for prev in placed:
                    same_lane = abs(prev.lane_y - m.lane_y) < 0.35
                    gap = 118.0 if same_lane else 88.0
                    if prev.world_x + gap > floor_x:
                        floor_x = prev.world_x + gap
                if m.world_x < floor_x:
                    m.world_x = floor_x
                placed.append(m)

        alive_street = len(alive_mobs)
        # Страховка: если игрок раньше 82% вынес всю улицу (FC + Overdrive), подтягиваем подкрепление справа
        if not boss_arena and alive_street == 0 and self.boss is not None:
            is_green = (self._next_mob_id % 3 == 2)
            hp = round(self._reinforce_hp * (1.18 if is_green else 0.92), 1)
            ly = self.Y_LANES[self._next_mob_id % len(self.Y_LANES)]
            mob = GoblinEnemy(
                id=self._next_mob_id,
                world_x=self.hero_world_x + 175.0,
                max_hp=hp,
                hp=hp,
                kind="green" if is_green else "purple",
                lane_y=ly,
            )
            self._next_mob_id += 1
            self.enemies.insert(-1, mob)
            if len(self.enemies) > 150:
                self.enemies = [e for e in self.enemies if e.kind == "boss" or e.state != "gone"]

        if (is_holding or overdrive) and len(self._sparks) < 10 and self._rand() < dt * 14.0:
            self._spawn_sparks(1, QColor(255, 225, 70) if overdrive else QColor(76, 232, 255), hero_hit=True)

        alive_sp: list[Spark] = []
        for sp in self._sparks:
            sp.life += dt
            if sp.life < sp.max_life:
                sp.x += sp.vx * dt
                sp.y += sp.vy * dt
                sp.vy += 260.0 * dt
                alive_sp.append(sp)
        self._sparks = alive_sp[-16:]

        alive_tx: list[CombatText] = []
        for ct in self._texts:
            ct.life += dt
            if ct.life < ct.max_life:
                ct.y -= 28.0 * dt
                alive_tx.append(ct)
        self._texts = alive_tx[-3:]

    def _spawn_sparks(self, count: int, color: QColor, burst: bool = False, hero_hit: bool = False) -> None:
        base_x = -38.0 if hero_hit else 36.0
        base_y = -42.0
        for _ in range(count):
            ang = self._rand() * 6.283
            spd = (95.0 + self._rand() * 140.0) if burst else (55.0 + self._rand() * 95.0)
            self._sparks.append(
                Spark(
                    x=base_x + (self._rand() - 0.5) * 16.0,
                    y=base_y + (self._rand() - 0.5) * 20.0,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 55.0,
                    size=2.4 + self._rand() * 2.8,
                    life=0.0,
                    max_life=0.32 + self._rand() * 0.22,
                    color=color,
                )
            )
        if len(self._sparks) > 16:
            self._sparks = self._sparks[-16:]

    def _spawn_text(self, text: str, x: float, y: float, color: QColor, big: bool = False) -> None:
        for ct in self._texts:
            if abs(ct.x - x) < 70.0 and abs(ct.y - y) < 22.0:
                ct.y -= 22.0
        self._texts.append(CombatText(text=text, x=x, y=y, life=0.0, max_life=0.75, color=color, big=big))
        if len(self._texts) > 3:
            self._texts = self._texts[-3:]

    # ── Главный рендер (чистый drawPixmap) ────────────────────────────────────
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

        self.atlas.ensure_scaled(h)
        painter.save()
        painter.setClipRect(QRectF(x0 + 2, y0 + 2, w - 4, h - 4))

        sx = math.sin(now * 62.0) * 6.0 * self._cam_shake if self._cam_shake > 0.01 else 0.0
        sy = math.cos(now * 51.0) * 4.0 * self._cam_shake if self._cam_shake > 0.01 else 0.0

        # 1. Бесшовный параллакс-фон зимней улицы
        if self.atlas.bg_tile is not None:
            tw = self.atlas.bg_tile.width()
            scroll_px = int((self.hero_world_x * 0.90) % tw)
            bx = x0 - scroll_px + int(sx)
            while bx < x0 + w + tw:
                painter.drawPixmap(bx, y0 + int(sy), self.atlas.bg_tile)
                bx += tw
        else:
            painter.fillRect(QRectF(x0, y0, w, h), QColor(18, 24, 46))

        scale = max(0.56, min(1.35, min(w / 460.0, h / 210.0)))
        self._last_base_scale = scale
        y_band = h * 0.072
        base_ground_y = y0 + h * 0.875 + sy
        hero_depth_y = base_ground_y + self.hero_lane_y * y_band
        hero_scale = scale * (1.0 + self.hero_lane_y * 0.07)
        hero_screen_x = x0 + w * 0.30 + self._hero_lunge * scale + sx

        # 2. 2.5D painter's sort по Y-линии: поверженные на асфальте, затем герой и живые враги сзади -> вперёд
        target_enemy = self._active_target()
        draw_dead: list[tuple[float, float, float, GoblinEnemy]] = []
        draw_alive: list[tuple[float, str, float, float, Optional[GoblinEnemy]]] = [
            (hero_depth_y, "hero", hero_screen_x, hero_scale, None)
        ]
        # Не показываем в кадре больше 5 живых рядовых гоблинов одновременно
        alive_shown = 0
        for e in self.enemies:
            if e.state == "gone":
                continue
            dx_world = e.world_x - self.hero_world_x
            ex = x0 + w * 0.30 + dx_world * 1.45 * scale + e.knock_x * scale + sx
            if ex < x0 - 120 or ex > x0 + w + 140:
                continue
            edepth_y = base_ground_y + e.lane_y * y_band
            es = scale * (1.0 + e.lane_y * 0.07)
            if e.state == "dead":
                draw_dead.append((edepth_y, ex, es, e))
            else:
                if e.kind != "boss":
                    if alive_shown >= 5:
                        continue
                    alive_shown += 1
                draw_alive.append((edepth_y, "enemy", ex, es, e))

        draw_dead.sort(key=lambda item: item[0])
        for edepth_y, ex, es, e in draw_dead:
            self._draw_enemy_sprite(painter, e, ex, edepth_y + e.knock_y * es, es, now, pulse)

        draw_alive.sort(key=lambda item: (item[0], 1 if item[1] == "hero" else 0))
        for edepth_y, kind, dx, ds, e in draw_alive:
            if kind == "hero":
                self._draw_hero_sprite(painter, dx, edepth_y, ds, now, pulse, overdrive, is_holding)
            elif e is not None:
                self._draw_enemy_sprite(painter, e, dx, edepth_y + e.knock_y * ds, ds, now, pulse)

        # 4. Двойная дуга удара (идёт за Y-линией героя)
        if self._hit_arc_t > 0.01:
            self._draw_hit_arc(painter, hero_screen_x + 36.0 * hero_scale, hero_depth_y - 48.0 * hero_scale, hero_scale)

        # 5. Искры и всплывающие тексты боя
        cx_fx = hero_screen_x + 18.0 * hero_scale
        cy_fx = hero_depth_y - 26.0 * hero_scale
        painter.setPen(Qt.PenStyle.NoPen)
        for sp in self._sparks:
            a = max(0, min(255, int((1.0 - sp.life / sp.max_life) * 255)))
            painter.setBrush(QColor(sp.color.red(), sp.color.green(), sp.color.blue(), a))
            painter.drawEllipse(QPointF(cx_fx + sp.x * hero_scale, cy_fx + sp.y * hero_scale), sp.size * hero_scale, sp.size * hero_scale)

        for ct in self._texts:
            a = max(0, min(255, int((1.0 - ct.life / ct.max_life) * 255)))
            painter.setFont(self._f_big if ct.big else self._f_hit)
            tx = cx_fx + ct.x * hero_scale
            ty = max(float(y0 + 54), min(float(y0 + h - 38), cy_fx + ct.y * hero_scale))
            painter.setPen(QColor(0, 0, 0, int(a * 0.85)))
            painter.drawText(QRectF(tx - 119, ty - 13, 240, 28), Qt.AlignmentFlag.AlignCenter, ct.text)
            painter.setPen(QColor(ct.color.red(), ct.color.green(), ct.color.blue(), a))
            painter.drawText(QRectF(tx - 120, ty - 14, 240, 28), Qt.AlignmentFlag.AlignCenter, ct.text)

        if self._flash_alpha > 0.02:
            painter.fillRect(QRectF(x0, y0, w, h), QColor(255, 235, 140, int(self._flash_alpha * 95)))

        self._draw_brawler_hud(painter, x0, y0, w, target_enemy)
        painter.restore()

    def _draw_hero_sprite(
        self,
        painter: QPainter,
        x: float,
        y: float,
        s: float,
        now: float,
        pulse: float,
        overdrive: bool,
        is_holding: bool,
    ) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        if overdrive or is_holding:
            painter.setBrush(QColor(255, 217, 61, 130) if overdrive else QColor(76, 232, 255, 110))
            painter.drawEllipse(QPointF(x, y), 38 * s, 10 * s)
        painter.setBrush(QColor(6, 10, 20, 155))
        painter.drawEllipse(QPointF(x, y), 26 * s, 7 * s)

        if self.hero_state == "attack":
            key = self.MOVE_KEYS[self.hero_move]
        elif self.hero_state == "hurt":
            key = "hurt"
        elif self.hero_state == "victory":
            key = "victory"
        else:
            key = "walk" if (int(self._walk_phase * 0.7) % 2 == 0) else "idle"

        pm = self.atlas.hero.get(key) or self.atlas.hero.get("idle")
        if pm is None:
            painter.setBrush(QColor(76, 232, 255))
            painter.drawRoundedRect(QRectF(x - 14 * s, y - 62 * s, 28 * s, 60 * s), 6, 6)
            return

        bob = abs(math.sin(self._walk_phase)) * 3.5 * s + pulse * 2.0 * s
        x_off = (14.0 * s) if key in ("front_kick", "back_kick", "cross") else 0.0
        ds = max(0.88, min(1.12, s / max(0.56, self._last_base_scale))) if hasattr(self, "_last_base_scale") else 1.0
        dw, dh = pm.width() * ds, pm.height() * ds
        px = x - dw * 0.48 + x_off
        py = y - dh + 4 * s - bob
        if abs(ds - 1.0) < 0.015:
            painter.drawPixmap(int(px), int(py), pm)
        else:
            painter.drawPixmap(QRectF(px, py, dw, dh), pm, QRectF(0, 0, pm.width(), pm.height()))

    def _draw_enemy_sprite(
        self,
        painter: QPainter,
        e: GoblinEnemy,
        x: float,
        y: float,
        s: float,
        now: float,
        pulse: float,
    ) -> None:
        is_boss = (e.kind == "boss")
        bank = self.atlas.boss if is_boss else (self.atlas.goblin_green if e.kind == "green" else self.atlas.goblin)
        key = e.state if e.state in ("idle", "attack", "hurt", "dead") else "idle"
        pm = bank.get(key) or bank.get("idle")
        shadow_rx = (pm.width() * 0.42) if (pm is not None and e.state == "dead") else ((38 if is_boss else 24) * s)
        painter.setPen(Qt.PenStyle.NoPen)
        if is_boss and e.state != "dead":
            painter.setBrush(QColor(195, 55, 255, 78))
            painter.drawEllipse(QPointF(x, y), 46 * s, 12 * s)
        painter.setBrush(QColor(6, 10, 20, 155))
        painter.drawEllipse(QPointF(x, y), shadow_rx, 7 * s)

        if pm is None:
            painter.setBrush(QColor(195, 70, 255) if is_boss else QColor(150, 95, 200))
            hh = 84 * s if is_boss else 54 * s
            painter.drawRoundedRect(QRectF(x - 16 * s, y - hh, 32 * s, hh), 6, 6)
            return

        bob = 0.0 if e.state == "dead" else (abs(math.sin(now * 6.0 + e.id)) * 2.5 * s + pulse * 1.8 * s)
        x_off = (-16.0 * s) if e.state == "attack" else 0.0
        ds = max(0.88, min(1.12, s / max(0.56, self._last_base_scale))) if hasattr(self, "_last_base_scale") else 1.0
        dw, dh = pm.width() * ds, pm.height() * ds
        px = x - dw * 0.50 + x_off
        py = y - dh + 4 * s - bob

        if e.state == "dead" and e.dead_timer > (2.2 if is_boss else 0.75):
            if int(now * 16) % 2 == 0:
                return
        if abs(ds - 1.0) < 0.015:
            painter.drawPixmap(int(px), int(py), pm)
        else:
            painter.drawPixmap(QRectF(px, py, dw, dh), pm, QRectF(0, 0, pm.width(), pm.height()))

        if e.state != "dead" and not is_boss and e.hp < e.max_hp:
            bw = 38 * s
            frac = max(0.0, e.hp / max(1.0, e.max_hp))
            by = py - 8
            painter.fillRect(QRectF(x - bw * 0.5, by, bw, 4.5 * s), QColor(15, 18, 32, 215))
            painter.fillRect(QRectF(x - bw * 0.5, by, bw * frac, 4.5 * s), QColor(255, 70, 95))

    def _draw_hit_arc(self, painter: QPainter, x: float, y: float, s: float) -> None:
        frac = min(1.0, self._hit_arc_t / 0.24)
        col = self.MOVE_COLORS[self._hit_arc_move]
        a = int(frac * 235)
        r = (40.0 if self._hit_arc_move == 3 else 24.0) * s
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

    def _draw_brawler_hud(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        target: Optional[GoblinEnemy],
    ) -> None:
        # Полупрозрачная подложка — HUD всегда читается поверх гирлянды и окон
        painter.fillRect(QRectF(x0 + 2, y0 + 2, w - 4, 34), QColor(8, 12, 24, 172))
        pad = 12
        bar_h = 9
        y_top = y0 + 9
        side_w = max(84, min(168, int(w * 0.29)))

        painter.setFont(self._f_hud)
        painter.setPen(QColor(255, 225, 70))
        painter.drawText(x0 + pad, y_top + 9, f"HERO  •  KO: {self.ko_count}")
        hb_y = y_top + 13
        painter.fillRect(QRectF(x0 + pad, hb_y, side_w, bar_h), QColor(14, 18, 34, 230))
        hp_frac = max(0.0, min(1.0, self.hero_hp / max(1.0, self.hero_max_hp)))
        hp_col = QColor(45, 240, 140) if hp_frac > 0.45 else QColor(255, 75, 95)
        painter.fillRect(QRectF(x0 + pad + 1, hb_y + 1, (side_w - 2) * hp_frac, bar_h - 2), hp_col)

        rx = x0 + w - pad - side_w
        if self.boss_defeated:
            painter.setPen(QColor(255, 225, 65))
            painter.drawText(QRectF(rx, y_top - 1, side_w, 16), Qt.AlignmentFlag.AlignRight, "★ STAGE COMPLETE!")
        elif target is not None:
            is_boss = (target.kind == "boss")
            name = "★ BIG GOBLIN" if is_boss else ("GOBLIN (GREEN)" if target.kind == "green" else "GOBLIN")
            painter.setPen(QColor(255, 110, 220) if is_boss else QColor(195, 175, 255))
            painter.drawText(QRectF(rx, y_top - 1, side_w, 16), Qt.AlignmentFlag.AlignRight, name)
            painter.fillRect(QRectF(rx, hb_y, side_w, bar_h), QColor(14, 18, 34, 230))
            efrac = max(0.0, min(1.0, target.hp / max(1.0, target.max_hp)))
            ecol = QColor(220, 60, 255) if is_boss else QColor(255, 85, 115)
            painter.fillRect(QRectF(rx + 1, hb_y + 1, (side_w - 2) * efrac, bar_h - 2), ecol)

        mid_x0 = x0 + pad + side_w + 14
        mid_w = rx - mid_x0 - 14
        if mid_w >= 60:
            my = hb_y + 4
            painter.setPen(QPen(QColor(95, 118, 170, 195), 2))
            painter.drawLine(QPointF(mid_x0, my), QPointF(mid_x0 + mid_w, my))
            prog = max(0.0, min(1.0, self.hero_world_x / (self.level_len * self.BOSS_START_FRAC)))
            painter.setPen(QPen(QColor(255, 217, 61), 2.5))
            painter.drawLine(QPointF(mid_x0, my), QPointF(mid_x0 + mid_w * prog, my))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(76, 232, 255))
            painter.drawEllipse(QPointF(mid_x0 + mid_w * prog, my), 4.0, 4.0)
            painter.setBrush(QColor(255, 70, 120) if not self.boss_defeated else QColor(45, 240, 140))
            painter.drawEllipse(QPointF(mid_x0 + mid_w, my), 4.5, 4.5)
