"""
beat_engine.py — Анализатор бита и музыкальный генератор ритм-чартов v18
(1/8-слотовый движок, память 4-тактовых лупов, якорные холды, Hand-Flow Solver,
относительный hold_note_ratio и умный импорт 4K .osu из Mapperatorinator).
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


LANES = ("LEFT", "DOWN", "UP", "RIGHT")
LANE_ARROWS = ("◀", "▼", "▲", "▶")
LANE_COLORS_HEX = ("#3be8ff", "#ff477e", "#2df08a", "#ffd93d")
LANE_COLORS_RGB = (
    (40, 220, 255),   # LEFT  - ледяной голубой
    (255, 50, 110),   # DOWN  - малиново-красный
    (30, 235, 110),   # UP    - ёлочный изумруд
    (255, 200, 30),   # RIGHT - новогоднее золото
)


@dataclass
class DifficultyConfig:
    key: str
    label: str
    perfect_ms: float
    good_ms: float
    sub_beat_prob: float
    double_prob: float
    skip_quiet_beat_prob: float
    scroll_sec: float
    beat_stride: int = 1
    min_gap_s: float = 0.42


DIFFICULTIES: dict[str, DifficultyConfig] = {
    "chill": DifficultyConfig(
        key="chill",
        label="Чилл (1/2 бита)",
        perfect_ms=115.0,
        good_ms=235.0,
        sub_beat_prob=0.0,
        double_prob=0.0,
        skip_quiet_beat_prob=0.15,
        scroll_sec=2.65,
        beat_stride=2,
        min_gap_s=0.75,
    ),
    "easy": DifficultyConfig(
        key="easy",
        label="Лёгкий",
        perfect_ms=95.0,
        good_ms=205.0,
        sub_beat_prob=0.0,
        double_prob=0.0,
        skip_quiet_beat_prob=0.45,
        scroll_sec=2.35,
        beat_stride=1,
        min_gap_s=0.48,
    ),
    "normal": DifficultyConfig(
        key="normal",
        label="Нормальный GTA",
        perfect_ms=80.0,
        good_ms=175.0,
        sub_beat_prob=0.0,
        double_prob=0.0,
        skip_quiet_beat_prob=0.12,
        scroll_sec=2.10,
        beat_stride=1,
        min_gap_s=0.46,
    ),
    "hard": DifficultyConfig(
        key="hard",
        label="Хард",
        perfect_ms=60.0,
        good_ms=135.0,
        sub_beat_prob=0.28,
        double_prob=0.08,
        skip_quiet_beat_prob=0.0,
        scroll_sec=1.65,
        beat_stride=1,
        min_gap_s=0.28,
    ),
    "chaos": DifficultyConfig(
        key="chaos",
        label="Хаос (Беспредел)",
        perfect_ms=48.0,
        good_ms=110.0,
        sub_beat_prob=0.60,
        double_prob=0.22,
        skip_quiet_beat_prob=0.0,
        scroll_sec=1.30,
        beat_stride=1,
        min_gap_s=0.19,
    ),
}


CHART_CACHE_VER = "v21"
FEAT_CACHE_VER = "v5"


@dataclass
class BeatNote:
    id: int
    time: float
    lane: int                   # 0..3 слева направо (4 верхние кнопки хитбокса)
    is_accent: bool = False
    chord_id: int = -1          # общий id для одновременных нот (2..4); -1 для одиночной
    hit_state: str = "pending"  # pending | perfect | good | miss
    role: str = "kick"          # kick | snare | cowbell | hat | synth
    duration: float = 0.0       # длительность зажатия (Hold/Sustain) в сек; 0 = обычная нота
    hold_state: str = "none"    # none | holding | done | broken
    sustain_kind: str = ""      # "" | "lead" | "bass" | "synth" | "chord"


@dataclass
class BeatChart:
    bpm: float
    duration: float
    notes: list[BeatNote]
    bass_env: np.ndarray     # 100 Гц нормированный пульс баса для анимации тачки/гирлянд
    env_sr: int = 100
    role_timeline: str = ""  # Компактная 25 Гц карта доминирующих ролей ('k','s','c','h','y')
    role_sr: int = 25
    roll_zones: list[tuple[float, float]] = field(default_factory=list)  # зоны ролла перед дропом
    source: str = "auto"     # "auto" | "osu" (внешний/AI Mapperatorinator .osu 4K)

    def role_at(self, t: float) -> str:
        """Возвращает музыкальную роль ('kick'|'snare'|'cowbell'|'hat'|'synth') в момент t."""
        if self.role_timeline and self.role_sr > 0:
            idx = max(0, min(len(self.role_timeline) - 1, int(round(t * self.role_sr))))
            ch = self.role_timeline[idx]
            role = _CHAR_TO_ROLE.get(ch)
            if role:
                return role
        if self.notes:
            nearest = min(self.notes, key=lambda n: abs(n.time - t))
            return nearest.role
        return "synth"


_ROLE_TO_CHAR = {"kick": "k", "snare": "s", "cowbell": "c", "hat": "h", "synth": "y"}
_CHAR_TO_ROLE = {v: k for k, v in _ROLE_TO_CHAR.items()}

_BAND_DEFS: tuple[tuple[str, float, float, int], ...] = (
    ("kick", 30.0, 165.0, 4),
    ("synth", 165.0, 620.0, 3),
    ("cowbell", 620.0, 1750.0, 3),
    ("snare", 1850.0, 5000.0, 3),
    ("hat", 5200.0, 11000.0, 3),
)
_ALL_BAND_DEFS: tuple[tuple[str, float, float, int], ...] = _BAND_DEFS + (
    ("lead", 1150.0, 3400.0, 3),
)


# ══════════════════════════════════════════════════════════════════════════════
#  КЭШ ОГИБАЮЩЕЙ И УМНЫЙ ПАРСЕР 4K .OSU (MAPPERATORINATOR / OSU!MANIA)
# ══════════════════════════════════════════════════════════════════════════════
def _encode_env_u8(env: np.ndarray) -> str:
    q = np.clip(np.round(env / 1.5 * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def _decode_env_u8(b64: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(b64.encode("ascii")), dtype=np.uint8)
    return (raw.astype(np.float32) * (1.5 / 255.0))


def find_osu_4k_chart(
    cache_dir: Optional[Path],
    track_hash: str,
    inst_path: Optional[Path] = None,
    diff_key: str = "normal",
) -> Optional[Path]:
    """Ищет готовую 4K osu!mania карту (.osu) в кэше (сначала под сложность, затем общую) или рядом с аудио."""
    cands: list[Path] = []
    if cache_dir is not None and track_hash:
        cands.extend([
            cache_dir / f"{track_hash}_osu_{diff_key}.osu",
            cache_dir / f"{track_hash}_osu.osu",
            cache_dir / f"{track_hash}.osu",
        ])
    if inst_path is not None:
        cands.append(inst_path.with_suffix(".osu"))
    for p in cands:
        if p.exists() and p.is_file() and p.stat().st_size > 20:
            return p
    return None


def _find_osu_file(inst_path: Path, track_hash: str, cache_dir: Optional[Path], diff_key: str = "normal") -> Optional[Path]:
    return find_osu_4k_chart(cache_dir, track_hash, inst_path=inst_path, diff_key=diff_key)


def load_osu_4k_notes(
    osu_path: Path,
    diff_key: str = "normal",
    density: float = 1.0,
    role_timeline: str = "",
    role_sr: int = 25,
) -> list[BeatNote]:
    """
    Парсит 4K .osu (в т.ч. из Mapperatorinator) и мягко адаптирует плотность под сложность:
    - отклоняет не-mania файлы (Mode != 3);
    - микро-холды (< 0.30 с) превращает в обычные нажатия, длинные холды сохраняет;
    - подставляет музыкальные роли из role_timeline для точных звуков RZA;
    - прореживает 16-й пулемёт/вокальный спам для chill / easy / normal / hard.
    """
    raw_groups: dict[int, list[dict]] = {}
    section = ""
    mode: Optional[int] = None
    key_count = 4

    try:
        lines = osu_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []

    for line in lines:
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s
            continue

        if section == "[General]" and s.startswith("Mode:"):
            try:
                mode = int(s.split(":", 1)[1].strip())
            except ValueError:
                pass
            continue
        if section == "[Difficulty]" and s.startswith("CircleSize:"):
            try:
                cs = int(round(float(s.split(":", 1)[1].strip())))
                if cs >= 1:
                    key_count = cs
            except ValueError:
                pass
            continue
        if section != "[HitObjects]" or "," not in s:
            continue

        parts = s.split(",")
        if len(parts) < 5:
            continue
        try:
            x = int(float(parts[0]))
            t_ms = int(round(float(parts[2])))
            typ = int(parts[3])
            hs = int(parts[4])
        except ValueError:
            continue
        if t_ms < 0:
            continue

        col = min(key_count - 1, max(0, (x * key_count) // 512))
        lane = col if key_count == 4 else min(3, max(0, (col * 4) // max(1, key_count)))
        dur = 0.0
        if (typ & 128) and len(parts) >= 6:
            try:
                end_ms = int(round(float(parts[5].split(":")[0])))
                raw_dur = (end_ms - t_ms) / 1000.0
                dur = round(min(2.4, raw_dur), 3) if raw_dur >= 0.30 else 0.0
            except ValueError:
                dur = 0.0

        bucket = t_ms // 12
        raw_groups.setdefault(bucket, []).append({
            "time": round(t_ms / 1000.0, 4),
            "lane": lane,
            "dur": dur,
            "hs": hs,
        })

    if mode is not None and mode != 3:
        return []
    if not raw_groups:
        return []

    def _pick_role(t_s: float, fallback: str) -> str:
        if role_timeline and role_sr > 0:
            ri = max(0, min(len(role_timeline) - 1, int(round(t_s * role_sr))))
            return _CHAR_TO_ROLE.get(role_timeline[ri], fallback)
        return fallback

    events: list[dict] = []
    for bucket in sorted(raw_groups.keys()):
        grp = raw_groups[bucket]
        by_lane: dict[int, dict] = {}
        for item in grp:
            ln = item["lane"]
            if ln not in by_lane or item["dur"] > by_lane[ln]["dur"]:
                by_lane[ln] = item
        uniq = sorted(by_lane.values(), key=lambda d: d["lane"])
        t = float(np.median([u["time"] for u in uniq]))
        max_dur = max(u["dur"] for u in uniq)
        hs_all = 0
        for u in uniq:
            hs_all |= u["hs"]

        is_snare = bool(hs_all & 8)
        is_accent = bool(hs_all & 2) or is_snare or len(uniq) >= 2
        prio = (
            (5 if max_dur >= 0.45 else (3 if max_dur >= 0.30 else 0))
            + (3 if is_snare else 0)
            + (2 if (hs_all & 2) else 0)
            + (2 if len(uniq) >= 2 else 0)
        )
        fb_role = "snare" if is_snare else ("synth" if max_dur >= 0.30 else ("kick" if (hs_all & 2) else "hat"))
        role = _pick_role(t, fb_role)
        events.append({
            "time": round(t, 4),
            "items": uniq,
            "max_dur": max_dur,
            "is_accent": is_accent,
            "prio": prio,
            "role": role,
        })

    base_gaps = {
        "chill": 0.72,
        "easy": 0.56,
        "normal": 0.42,
        "hard": 0.20,
        "chaos": 0.0,
    }
    min_gap = base_gaps.get(diff_key, 0.42) / max(0.6, min(1.5, float(density)))
    max_chord = 1 if diff_key == "chill" else (2 if diff_key in ("easy", "normal") else 4)

    kept: list[dict] = []
    for ev in events:
        if not kept or min_gap <= 0.0:
            kept.append(ev)
            continue
        prev = kept[-1]
        if ev["time"] - prev["time"] < min_gap:
            if ev["prio"] > prev["prio"]:
                kept[-1] = ev
            continue
        kept.append(ev)

    notes: list[BeatNote] = []
    nid = 0
    cid_seq = 1
    for i, ev in enumerate(kept):
        items = ev["items"][:max_chord]
        cid = -1
        if len(items) >= 2:
            cid = cid_seq
            cid_seq += 1
        for u in items:
            dur = 0.0 if diff_key == "chill" else u["dur"]
            if dur > 0.0:
                for j in range(i + 1, len(kept)):
                    if any(nu["lane"] == u["lane"] for nu in kept[j]["items"][:max_chord]):
                        dur = min(dur, round(kept[j]["time"] - ev["time"] - 0.06, 3))
                        break
                if dur < 0.28:
                    dur = 0.0
            skind = "chord" if (dur >= 0.30 and len(items) >= 3) else ("lead" if dur >= 0.90 else ("synth" if dur >= 0.30 else ""))
            notes.append(BeatNote(
                id=nid,
                time=ev["time"],
                lane=u["lane"],
                is_accent=ev["is_accent"],
                chord_id=cid,
                role=ev["role"],
                duration=dur,
                sustain_kind=skind,
            ))
            nid += 1
    return notes


# ══════════════════════════════════════════════════════════════════════════════
#  ИЗВЛЕЧЕНИЕ DSP-ПРИЗНАКОВ, РОЛЕЙ, BPM И ДРОПОВ
# ══════════════════════════════════════════════════════════════════════════════
def _norm_envelope(x: np.ndarray) -> np.ndarray:
    mx = float(np.percentile(x, 99.5)) if len(x) else 1.0
    return np.clip(x / max(mx, 1e-6), 0.0, 1.5).astype(np.float32)


def _extract_band_features(
    inst_path: Path, env_sr: int = 100
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """
    Возвращает (full_rms_norm, band_rms_map, band_onset_map, duration).
    Каждый onset нормирован относительно своей полосы с защитой от шума в пустых полосах.
    """
    data, sr = sf.read(str(inst_path), dtype="float32")
    mono = data.mean(axis=1) if data.ndim > 1 else data
    duration = len(mono) / max(1, sr)

    hop = max(1, sr // env_sr)
    n_frames = len(mono) // hop
    if n_frames < 10:
        z = np.zeros(max(1, n_frames), dtype=np.float32)
        return z, {b[0]: z for b in _ALL_BAND_DEFS}, {b[0]: z for b in _ALL_BAND_DEFS}, duration

    trimmed = mono[: n_frames * hop]
    full_rms_raw = np.sqrt(np.mean(trimmed.reshape(n_frames, hop) ** 2, axis=1)).astype(np.float32)
    nonzero_full = full_rms_raw[full_rms_raw > 1e-4]
    global_med = float(np.median(nonzero_full)) if len(nonzero_full) else 0.02
    min_band_floor = max(1e-4, global_med * 0.04)

    band_rms: dict[str, np.ndarray] = {}
    band_onset: dict[str, np.ndarray] = {}
    for name, lo_hz, hi_hz, order in _ALL_BAND_DEFS:
        top = min(hi_hz, sr * 0.45)
        if lo_hz >= top:
            band_rms[name] = np.zeros(n_frames, dtype=np.float32)
            band_onset[name] = np.zeros(n_frames, dtype=np.float32)
            continue
        sos = butter(order, [lo_hz, top], btype="bandpass", fs=sr, output="sos")
        sig = sosfiltfilt(sos, trimmed)
        rms = np.sqrt(np.mean(sig.reshape(n_frames, hop) ** 2, axis=1)).astype(np.float32)
        onset_raw = np.maximum(0.0, rms - 0.80 * np.roll(rms, 1)).astype(np.float32)
        onset_raw[0] = 0.0
        nz = onset_raw[onset_raw > 1e-5]
        scale = max(float(np.percentile(nz, 92)) if len(nz) > 8 else 0.0, min_band_floor)
        band_rms[name] = rms
        band_onset[name] = np.clip(onset_raw / scale, 0.0, 2.5).astype(np.float32)

    band_rms["_full_raw"] = full_rms_raw
    return _norm_envelope(full_rms_raw), band_rms, band_onset, duration


def _compute_envelopes(inst_path: Path, env_sr: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Совместимая обёртка: возвращает (full_rms, low_onset, high_onset, duration) на частоте env_sr."""
    full_rms, _, band_onset, duration = _extract_band_features(inst_path, env_sr=env_sr)
    low_onset = _norm_envelope(band_onset["kick"])
    hi_onset = _norm_envelope(np.maximum(band_onset["snare"], band_onset["cowbell"] * 0.85))
    return full_rms, low_onset, hi_onset, duration


def _classify_frame_role(
    idx: int,
    band_rms: dict[str, np.ndarray],
    band_onset: dict[str, np.ndarray],
    env_sr: int,
    is_sub: bool = False,
    is_accent: bool = False,
    is_double: bool = False,
) -> str:
    """Определяет доминирующую музыкальную роль удара в окрестности кадра idx."""
    lo = max(0, idx - max(1, int(0.025 * env_sr)))
    hi = min(len(band_onset["kick"]), idx + max(2, int(0.045 * env_sr)))
    if lo >= hi:
        return "kick"

    total_rms = float(np.max(band_rms["_full_raw"][lo:hi])) + 1e-5
    peaks: dict[str, float] = {}
    shares: dict[str, float] = {}
    for name, *_ in _BAND_DEFS:
        peaks[name] = float(np.max(band_onset[name][lo:hi]))
        shares[name] = float(np.max(band_rms[name][lo:hi])) / total_rms

    hi_sus = min(len(band_rms["synth"]), idx + max(4, int(0.12 * env_sr)))
    synth_sustain = float(np.mean(band_rms["synth"][idx:hi_sus])) / total_rms

    scores = {
        "kick": peaks["kick"] * (0.60 + 0.55 * min(1.0, shares["kick"] * 2.2)),
        "snare": peaks["snare"] * (0.60 + 0.65 * min(1.0, shares["snare"] * 3.0)) * (1.35 if peaks["snare"] >= 0.75 else 1.0),
        "hat": peaks["hat"] * (0.55 + 0.65 * min(1.0, shares["hat"] * 2.0)),
        "cowbell": (
            peaks["cowbell"]
            * (0.60 + 0.65 * min(1.0, shares["cowbell"] * 3.2))
            * min(1.40, max(0.75, peaks["cowbell"] / max(0.35, peaks["hat"] * 0.8 + peaks["snare"] * 0.6)))
        ),
        "synth": (
            max(peaks["synth"], synth_sustain * 1.35)
            * (0.55 + 0.65 * min(1.0, shares["synth"] * 2.8))
        ),
    }

    if is_sub:
        scores["hat"] *= 1.25
        scores["cowbell"] *= 1.10
    if is_double or is_accent:
        scores["synth"] *= 1.18
        scores["kick"] *= 1.06

    return max(scores, key=lambda r: scores[r])


def _build_role_timeline(
    band_rms: dict[str, np.ndarray],
    band_onset: dict[str, np.ndarray],
    env_sr: int,
    role_sr: int = 25,
) -> str:
    n_frames = len(band_onset["kick"])
    if n_frames == 0:
        return ""
    step = max(1, env_sr // max(1, role_sr))
    chars: list[str] = []
    for idx in range(0, n_frames, step):
        role = _classify_frame_role(idx, band_rms, band_onset, env_sr)
        chars.append(_ROLE_TO_CHAR.get(role, "y"))
    return "".join(chars)


def _estimate_bpm_and_phase(onset: np.ndarray, env_sr: int) -> tuple[float, float]:
    """Совместимый фолбэк-оценщик BPM/фазы по одиночной огибающей."""
    if len(onset) < env_sr * 4:
        return 100.0, 0.0
    n = len(onset)
    t_seg = np.arange(n) / env_sr
    bpms = np.linspace(64.0, 162.0, 197)
    ang = 2.0 * np.pi * np.outer(bpms / 60.0, t_seg)
    scores = np.abs(np.exp(1j * ang) @ onset)
    bpm = float(bpms[int(np.argmax(scores))])
    while bpm > 124.0:
        bpm *= 0.5
    per = 60.0 / bpm
    steps = max(20, int(per * env_sr))
    bins = (np.mod(t_seg, per) / per * steps).astype(int) % steps
    prof = np.bincount(bins, weights=onset, minlength=steps)
    return bpm, float(int(np.argmax(prof)) / steps * per)


def _estimate_segment_bpm(
    seg_d: np.ndarray,
    seg_s: np.ndarray,
    seg_rms: np.ndarray,
    env_sr: int,
    act_thresh: float,
) -> float:
    n = len(seg_d)
    if n < env_sr * 4:
        return 100.0
    win = 8 * env_sr
    hop = 2 * env_sr
    bpms = np.linspace(60.0, 168.0, 433)
    t_win = np.arange(min(win, n)) / env_sr
    exp_beat = np.exp(-1j * (2.0 * np.pi / 60.0) * np.outer(bpms, t_win))
    exp_half = np.exp(-1j * (np.pi / 60.0) * np.outer(bpms, t_win))

    spec = np.zeros(len(bpms), dtype=np.float64)
    for st in range(0, max(1, n - win + 1), hop):
        w_full = seg_rms[st : st + len(t_win)]
        if len(w_full) < len(t_win) or float(np.mean(w_full)) < act_thresh:
            continue
        sd_w = seg_d[st : st + len(t_win)]
        ss_w = seg_s[st : st + len(t_win)]
        spec += (
            (np.abs(exp_beat @ sd_w) / len(t_win)) * 0.55
            + (np.abs(exp_half @ ss_w) / len(t_win)) * 0.50
            + (np.abs(exp_beat @ ss_w) / len(t_win)) * 0.45
        )

    if float(np.max(spec)) <= 0.0:
        t_all = np.arange(n) / env_sr
        raw_bpm = float(bpms[int(np.argmax(np.abs(np.exp(-1j * (2.0 * np.pi / 60.0) * np.outer(bpms, t_all)) @ seg_d)))])
    else:
        raw_bpm = float(bpms[int(np.argmax(spec))])

    groove_bpm = raw_bpm
    while groove_bpm < 58.0:
        groove_bpm *= 2.0
    while groove_bpm > 122.0:
        groove_bpm *= 0.5
    return groove_bpm


def _bpm_ratio_diff(a: float, b: float) -> float:
    best = 1e9
    for mult in (0.5, 1.0, 2.0):
        c = b * mult
        err = abs(a - c) / max(a, c, 1e-6)
        if err < best:
            best = err
    return best


def _track_beats_segment(
    seg_rms: np.ndarray,
    seg_d: np.ndarray,
    seg_s: np.ndarray,
    env_sr: int,
    t_offset_s: float = 0.0,
) -> tuple[float, np.ndarray]:
    n = len(seg_d)
    if n < env_sr * 4:
        return 100.0, np.arange(t_offset_s + 0.5, t_offset_s + max(1.0, n / env_sr), 0.6, dtype=np.float32)

    nonzero = seg_rms[seg_rms > 0.02]
    act_thresh = float(np.percentile(nonzero, 25)) if len(nonzero) > 20 else 0.05
    groove_bpm = _estimate_segment_bpm(seg_d, seg_s, seg_rms, env_sr, act_thresh)

    active_mask = seg_rms >= act_thresh
    t_all = np.arange(n) / env_sr
    t_act = t_all[active_mask] if np.any(active_mask) else t_all
    d_act = seg_d[active_mask] if np.any(active_mask) else seg_d

    fine_bpms = np.linspace(max(55.0, groove_bpm - 2.0), groove_bpm + 2.0, 201)
    exp_f1 = np.exp(-1j * (2.0 * np.pi / 60.0) * np.outer(fine_bpms, t_act))
    exp_f2 = np.exp(-1j * (4.0 * np.pi / 60.0) * np.outer(fine_bpms, t_act))
    fine_scores = np.abs(exp_f1 @ d_act) + 0.45 * np.abs(exp_f2 @ d_act)
    best_bpm = float(fine_bpms[int(np.argmax(fine_scores))])

    per_s = 60.0 / max(40.0, best_bpm)
    p_frames = per_s * env_sr

    k_g = np.exp(-0.5 * (np.arange(-3, 4) / 1.4) ** 2)
    k_g /= k_g.sum()
    score_env = np.convolve(seg_d, k_g, mode="same").astype(np.float64)
    med_sc = float(np.mean(score_env[active_mask])) if np.any(active_mask) else 0.1
    med_sc = max(med_sc, 0.03)

    lo_off = max(1, int(round(0.82 * p_frames)))
    hi_off = max(lo_off + 1, int(round(1.18 * p_frames)))
    offs = np.arange(lo_off, hi_off + 1)
    tightness = 420.0 * med_sc
    penalties = -tightness * (np.log(offs / p_frames) ** 2)

    cum = score_env.copy()
    back = np.full(n, -1, dtype=np.int32)
    for t_i in range(hi_off, n):
        prev = cum[t_i - offs] + penalties
        bi = int(np.argmax(prev))
        cum[t_i] += prev[bi]
        back[t_i] = t_i - offs[bi]

    end_start = max(0, n - int(2.2 * p_frames))
    cur = end_start + int(np.argmax(cum[end_start:]))
    beats: list[float] = []
    while cur >= 0:
        beats.append(t_offset_s + cur / env_sr)
        cur = int(back[cur])
    beats.reverse()
    return best_bpm, np.asarray(beats, dtype=np.float32)


def _track_groove_beats(
    full_rms: np.ndarray,
    band_onset: dict[str, np.ndarray],
    env_sr: int = 200,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Высокоточный трекер долей с авто-детектом смены бита (фристайл-сессии)."""
    k_on = _norm_envelope(band_onset["kick"])
    s_on = _norm_envelope(band_onset["snare"])
    drum_comb = np.clip(k_on * 0.65 + s_on * 0.80, 0.0, 2.0).astype(np.float32)
    n = len(drum_comb)
    if n < env_sr * 4:
        return 100.0, np.arange(0.5, max(1.0, n / env_sr), 0.6), drum_comb

    splits: list[int] = [0]
    if n >= env_sr * 60:
        nonzero = full_rms[full_rms > 0.02]
        act_t = float(np.percentile(nonzero, 25)) if len(nonzero) > 20 else 0.05
        blk = env_sr
        n_sec = n // blk
        sec_rms = np.mean(full_rms[: n_sec * blk].reshape(n_sec, blk), axis=1)
        quiet_thr = max(0.12, act_t * 0.90)
        is_q = sec_rms < quiet_thr
        i = 25
        while i < n_sec - 25:
            if is_q[i]:
                j = i
                while j < n_sec and is_q[j]:
                    j += 1
                if (j - i) >= 4:
                    prev_st = splits[-1] // blk
                    if (i - prev_st) >= 25 and (n_sec - j) >= 25:
                        p_loud = float(np.mean(sec_rms[prev_st:i]))
                        n_loud = float(np.mean(sec_rms[j : min(n_sec, j + 30)]))
                        if p_loud >= 0.20 and n_loud >= 0.20:
                            b_prev = _estimate_segment_bpm(
                                drum_comb[prev_st * blk : i * blk],
                                s_on[prev_st * blk : i * blk],
                                full_rms[prev_st * blk : i * blk],
                                env_sr,
                                act_t,
                            )
                            b_next = _estimate_segment_bpm(
                                drum_comb[j * blk : min(n, (j + 60) * blk)],
                                s_on[j * blk : min(n, (j + 60) * blk)],
                                full_rms[j * blk : min(n, (j + 60) * blk)],
                                env_sr,
                                act_t,
                            )
                            if _bpm_ratio_diff(b_prev, b_next) >= 0.065:
                                splits.append(max(i * blk, (j - 1) * blk))
                i = j
            else:
                i += 1
    splits.append(n)

    if len(splits) <= 2:
        bpm, beats = _track_beats_segment(full_rms, drum_comb, s_on, env_sr, 0.0)
        return bpm, beats, drum_comb

    all_beats: list[np.ndarray] = []
    main_bpm = 100.0
    longest = -1
    for a, b in zip(splits[:-1], splits[1:]):
        if b - a < env_sr * 4:
            continue
        seg_bpm, seg_beats = _track_beats_segment(full_rms[a:b], drum_comb[a:b], s_on[a:b], env_sr, a / env_sr)
        if (b - a) > longest:
            longest = b - a
            main_bpm = seg_bpm
        all_beats.append(seg_beats)
    merged_beats = np.concatenate(all_beats) if all_beats else np.array([], dtype=np.float32)
    return main_bpm, merged_beats, drum_comb


def _detect_drops_and_rolls(
    bass_env: np.ndarray,
    kick_rms: np.ndarray,
    env_sr: int,
    feat_sr: int,
    beats: np.ndarray,
    duration: float,
) -> tuple[list[float], list[tuple[float, float]]]:
    """
    Находит реальные дропы трека (с 4-секундной защитой от 1-секундных пауз-вдохов внутри одного лупа
    и детектом плавного разгона Beat 1 -> Beat 2).
    """
    n = len(bass_env)
    win = int(1.6 * env_sr)
    win_long = int(4.0 * env_sr)
    if n < win * 4 or duration < 14.0:
        return [], []

    step_k = max(1, feat_sr // max(1, env_sr))
    k_100 = kick_rms[::step_k][:n]
    if len(k_100) < n:
        k_100 = np.pad(k_100, (0, n - len(k_100)))
    k_nz = k_100[k_100 > 1e-4]
    k_p95 = max(float(np.percentile(k_nz, 95)) if len(k_nz) else 1.0, 1e-4)
    k_norm = np.clip(k_100 / k_p95, 0.0, 1.5)

    csum = np.concatenate(([0.0], np.cumsum(bass_env, dtype=np.float64)))
    ksum = np.concatenate(([0.0], np.cumsum(k_norm, dtype=np.float64)))

    drops: list[float] = []
    rolls: list[tuple[float, float]] = []
    step = max(1, env_sr // 5)
    last_drop = -100.0

    for i in range(win + int(2.0 * env_sr), n - win, step):
        t = i / env_sr
        if t - last_drop < 14.0 or t > duration - 4.0:
            continue
        prev_e = (csum[i] - csum[i - win]) / win
        next_e = (csum[i + win] - csum[i]) / win
        prev_k = (ksum[i] - ksum[i - win]) / win
        next_k = (ksum[i + win] - ksum[i]) / win

        # 4-секундное окно ДО короткой ямы и ПОСЛЕ дропа
        pl_lo = max(0, i - win - win_long)
        pl_hi = max(pl_lo + 1, i - win)
        prev_long_e = (csum[pl_hi] - csum[pl_lo]) / (pl_hi - pl_lo)
        nl_hi = min(n, i + win_long)
        next_long_e = (csum[nl_hi] - csum[i]) / max(1, nl_hi - i)

        # Защита от 1-секундной паузы-вдоха внутри одного и того же лупа (без фейковых MASH!)
        same_loop_dip = (prev_long_e >= next_long_e * 0.72) and (prev_long_e >= 0.25)
        if same_loop_dip:
            continue

        is_intro_drop = (prev_e < 0.16 and next_e > 0.25 and (next_e - prev_e) >= 0.17)
        is_classic_drop = (prev_e < 0.38 and next_e > 0.54 and (next_e - prev_e) >= 0.24)
        is_step_drop = (
            0.16 <= prev_long_e < 0.44
            and next_long_e > 0.52
            and (next_long_e / max(prev_long_e, 0.05)) >= 1.52
            and (next_k - prev_k) >= 0.08
        )
        if is_intro_drop or is_classic_drop or is_step_drop:
            drop_t = t
            if len(beats) > 0:
                bi = int(np.argmin(np.abs(beats - t)))
                if abs(float(beats[bi]) - t) <= 0.45:
                    drop_t = float(beats[bi])
            drops.append(round(drop_t, 4))
            zs = max(2.2, round(drop_t - 1.55, 3))
            ze = round(drop_t - 0.35, 3)
            if ze - zs >= 0.75:
                rolls.append((zs, ze))
            last_drop = drop_t
            if len(drops) >= 6:
                break
    return drops, rolls


def _detect_roll_zones(bass_env: np.ndarray, env_sr: int, duration: float) -> list[tuple[float, float]]:
    _, rolls = _detect_drops_and_rolls(bass_env, np.zeros_like(bass_env), env_sr, env_sr, np.array([]), duration)
    return rolls


def _load_or_extract_features(
    inst_path: Path,
    track_hash: str,
    cache_dir: Optional[Path],
    feat_sr: int = 200,
    bass_sr: int = 100,
    role_sr: int = 25,
) -> dict:
    """Кэширует общие DSP-признаки трека отдельно от сложности."""
    feat_file: Optional[Path] = None
    if cache_dir is not None and track_hash:
        cache_dir.mkdir(parents=True, exist_ok=True)
        feat_file = cache_dir / f"{track_hash}_features_{FEAT_CACHE_VER}.npz"

    if feat_file and feat_file.exists():
        try:
            z = np.load(str(feat_file), allow_pickle=False)
            band_rms = {name: z[f"rms_{name}"] for name, *_ in _ALL_BAND_DEFS}
            band_rms["_full_raw"] = z["rms_full_raw"]
            band_onset = {name: z[f"on_{name}"] for name, *_ in _ALL_BAND_DEFS}
            roll_arr = z["roll_zones"]
            roll_zones = [(float(a), float(b)) for a, b in roll_arr] if roll_arr.ndim == 2 and len(roll_arr) else []
            drop_arr = z["drop_times"] if "drop_times" in z else np.zeros((0,), dtype=np.float32)
            drop_times = [float(x) for x in drop_arr] if len(drop_arr) else []
            return {
                "full_rms": z["full_rms"],
                "bass_env": z["bass_env"],
                "band_rms": band_rms,
                "band_onset": band_onset,
                "duration": float(z["duration"]),
                "bpm": float(z["bpm"]),
                "beats": z["beats"],
                "drum_comb": z["drum_comb"],
                "role_timeline": str(z["role_timeline"].item()),
                "roll_zones": roll_zones,
                "drop_times": drop_times,
            }
        except Exception:
            pass

    full_rms, band_rms, band_onset, duration = _extract_band_features(inst_path, env_sr=feat_sr)
    bass_env = full_rms[::2] if len(full_rms) >= 2 else full_rms
    bpm, beats, drum_comb = _track_groove_beats(full_rms, band_onset, env_sr=feat_sr)
    role_timeline = _build_role_timeline(band_rms, band_onset, env_sr=feat_sr, role_sr=role_sr)
    drop_times, roll_zones = _detect_drops_and_rolls(bass_env, band_rms["kick"], bass_sr, feat_sr, beats, duration)

    if feat_file:
        try:
            save_dict: dict = {
                "full_rms": full_rms.astype(np.float32),
                "bass_env": bass_env.astype(np.float32),
                "rms_full_raw": band_rms["_full_raw"].astype(np.float32),
                "duration": np.float32(duration),
                "bpm": np.float32(bpm),
                "beats": beats.astype(np.float32),
                "drum_comb": drum_comb.astype(np.float32),
                "role_timeline": np.array(role_timeline),
                "roll_zones": np.asarray(roll_zones, dtype=np.float32).reshape(-1, 2) if roll_zones else np.zeros((0, 2), dtype=np.float32),
                "drop_times": np.asarray(drop_times, dtype=np.float32),
            }
            for name, *_ in _ALL_BAND_DEFS:
                save_dict[f"rms_{name}"] = band_rms[name].astype(np.float32)
                save_dict[f"on_{name}"] = band_onset[name].astype(np.float32)
            np.savez_compressed(str(feat_file), **save_dict)
        except Exception:
            pass

    return {
        "full_rms": full_rms,
        "bass_env": bass_env,
        "band_rms": band_rms,
        "band_onset": band_onset,
        "duration": duration,
        "bpm": bpm,
        "beats": beats,
        "drum_comb": drum_comb,
        "role_timeline": role_timeline,
        "roll_zones": roll_zones,
        "drop_times": drop_times,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ СЕТКИ, ИНТРО, ЛУПОВ И ПЛАНИРОВЩИКА ПАЛЬЦЕВ (v18)
# ══════════════════════════════════════════════════════════════════════════════
def _snap_to_onset(
    t: float, onset: np.ndarray, env_sr: int, max_shift_s: float = 0.036, min_strength: float = 0.0
) -> float:
    c = int(round(t * env_sr))
    w = int(round(max_shift_s * env_sr))
    lo = max(0, c - w)
    hi = min(len(onset), c + w + 1)
    if lo >= hi:
        return t
    seg = onset[lo:hi]
    best = int(np.argmax(seg))
    peak = float(seg[best])
    if peak >= min_strength and peak > np.mean(onset) * 0.7:
        return (lo + best) / env_sr
    return t


def _snap_hold_end(start_t: float, raw_end_t: float, beats: np.ndarray, period: float, max_shift_s: float = 0.085) -> float:
    """Притягивает конец зажатия к ближайшей доле или полудоле (±85 мс), чтобы отпускание звучало в бит."""
    if len(beats) < 2 or raw_end_t <= start_t + 0.35:
        return raw_end_t
    idx = int(np.searchsorted(beats, raw_end_t))
    best_e = raw_end_t
    best_err = max_shift_s + 1e-4
    for bi in (idx - 1, idx):
        if 0 <= bi < len(beats):
            b0 = float(beats[bi])
            per = float(beats[bi + 1] - beats[bi]) if bi + 1 < len(beats) else period
            per = per if 0.25 <= per <= 1.6 else period
            for frac in (0.0, 0.5, 1.0):
                cand = b0 + frac * per
                if cand <= start_t + 0.38:
                    continue
                err = abs(cand - raw_end_t)
                if err < best_err:
                    best_err = err
                    best_e = cand
    return best_e if best_err <= max_shift_s else raw_end_t


def _detect_intro_buzz_holds(
    band_rms: dict[str, np.ndarray],
    band_onset: dict[str, np.ndarray],
    bp_clusters: list[dict],
    feat_sr: int,
    first_loud_t: float,
    period: float,
    beats: Optional[np.ndarray] = None,
    parity: int = 0,
    diff_key: str = "normal",
) -> list[tuple[float, float, list[int]]]:
    """
    Находит ВСЕ 2-дольные жужжащие синт-фразы в интро (включая тихий фейд-ин с 1-го цикла!)
    и возвращает (start_s, dur_s, lanes) — чередующиеся [0, 3] <-> [1, 2] на жирном синте.
    """
    syn_r = band_rms.get("synth")
    fr = band_rms.get("_full_raw")
    sn_on = band_onset.get("snare")
    if syn_r is None or fr is None or sn_on is None or first_loud_t < 6.0 or beats is None or len(beats) < 4:
        return []

    end_i = min(len(syn_r), int((first_loud_t - 0.15) * feat_sr))
    start_i = int(1.6 * feat_sr)
    if end_i - start_i < feat_sr * 2:
        return []

    k = max(3, int(0.18 * feat_sr))
    ss = np.convolve(syn_r[:end_i], np.ones(k, dtype=np.float32) / k, mode="same")

    bars: list[dict] = []
    n_beats = len(beats)
    for bi in range(n_beats - 1):
        if (bi - parity) % 2 != 0:
            continue
        b0 = float(beats[bi])
        if b0 < 1.6 or b0 > first_loud_t - 0.50:
            continue
        bi_end = min(bi + 2, n_beats - 1)
        b1 = min(float(beats[bi_end]), first_loud_t - 0.05)
        if b1 - b0 < max(0.65, period * 0.90):
            continue
        i0 = max(0, int(round(b0 * feat_sr)))
        i1 = min(len(fr), len(ss), int(round(b1 * feat_sr)))
        if i1 <= i0 + 20:
            continue
        syn_m = float(np.mean(syn_r[i0:i1]))
        raw_m = float(np.mean(fr[i0:i1]))
        syn_sh = syn_m / max(raw_m, 1e-5)
        sn_max = float(np.max(sn_on[i0:i1]))
        sn_mean = float(np.mean(sn_on[i0:i1]))
        sub_bp = [c for c in bp_clusters if b0 - 0.12 <= float(c["time"]) <= b1 + 0.12]
        long_cnt = sum(
            1 for c in sub_bp
            if float(c.get("dur", 0.0)) >= 0.55 and float(c.get("sustain_mean", 0.0)) >= 0.45
        )
        short_cnt = sum(1 for c in sub_bp if float(c.get("dur", 0.0)) < 0.40)
        bars.append({
            "bi": bi, "b0": b0, "b1": b1, "i0": i0, "i1": i1,
            "syn_m": syn_m, "raw_m": raw_m, "syn_sh": syn_sh,
            "sn_max": sn_max, "sn_mean": sn_mean,
            "bp_n": len(sub_bp), "long_cnt": long_cnt, "short_cnt": short_cnt,
            "confirmed": False,
        })

    if not bars:
        return []

    nz = ss[start_i:end_i]
    nz = nz[nz > 0.002]
    if len(nz) < feat_sr:
        return []
    base = float(np.percentile(nz, 20))
    bar_syn_thr = max(base * 1.75, 0.011)

    # 1-й проход: уверенные якорные циклы (отсекаем разговорный скит)
    for b in bars:
        if b["syn_m"] >= bar_syn_thr and b["syn_sh"] >= 0.42 and b["sn_max"] <= 0.85 and b["sn_mean"] <= 0.11:
            bp_ok = (not bp_clusters) or (
                b["bp_n"] >= 2 and not (b["long_cnt"] >= 2 or (b["long_cnt"] >= 1 and b["short_cnt"] < 3))
            )
            if bp_ok:
                b["confirmed"] = True

    conf = [b for b in bars if b["confirmed"]]
    if not conf:
        return []

    # 2-й проход (BACKFILL): подтягиваем ранние тихие циклы фейд-ина с 1-го такта
    ref_syn = float(np.median([b["syn_m"] for b in conf]))
    first_conf_t = conf[0]["b0"]
    for b in bars:
        if b["confirmed"]:
            continue
        if b["b0"] < first_conf_t and b["raw_m"] >= 0.006:
            if b["syn_m"] >= max(0.004, ref_syn * 0.28) and b["syn_sh"] >= 0.34 and b["sn_max"] <= 0.90:
                b["confirmed"] = True

    out: list[tuple[float, float, list[int]]] = []
    single_seq = (0, 2, 1, 3)
    for b in bars:
        if not b["confirmed"]:
            continue
        dur = round((b["b1"] - 0.12) - b["b0"], 3)
        if dur < 0.48:
            continue
        if diff_key in ("normal", "hard", "chaos"):
            lanes = [0, 3] if (len(out) % 2 == 0) else [1, 2]
        else:
            lanes = [single_seq[len(out) % 4]]
        out.append((round(b["b0"], 4), dur, lanes))
    return out


def _detect_intro_sample_notes(
    full_rms: np.ndarray,
    band_rms: dict[str, np.ndarray],
    feat_sr: int,
    first_loud_t: float,
    in_roll_fn,
    min_t: float = 1.0,
    min_gap_s: float = 0.55,
) -> list[tuple[float, float]]:
    """Находит тихие отчётливые семплированные ноты/колокольчики/пианино в интро ДО дропа."""
    if first_loud_t < 4.0:
        return []
    full_raw = band_rms.get("_full_raw")
    syn_r = band_rms.get("synth")
    cow_r = band_rms.get("cowbell")
    if full_raw is None or syn_r is None:
        return []
    end_idx = min(len(full_raw), int((first_loud_t - 0.15) * feat_sr))
    start_idx = max(int(min_t * feat_sr), 0)
    if end_idx - start_idx < feat_sr * 2:
        return []

    nz_syn = syn_r[syn_r > 1e-4]
    p95_syn = max(float(np.percentile(nz_syn, 95)) if len(nz_syn) > 20 else 0.0, 1e-4)
    mel = syn_r[:end_idx] + (0.6 * cow_r[:end_idx] if cow_r is not None else 0.0)
    mel_floor = max(p95_syn * 0.24, 0.005)
    raw_floor = 0.015

    peaks: list[float] = []
    i = start_idx
    min_dist = int(min_gap_s * feat_sr)
    while i < end_idx - 10:
        if float(full_raw[i]) >= raw_floor and float(mel[i]) >= mel_floor:
            prev_lo = max(0, i - int(0.35 * feat_sr))
            prev_hi = max(prev_lo + 1, i - int(0.05 * feat_sr))
            prev_med = float(np.median(full_raw[prev_lo:prev_hi])) + 1e-5
            j_pk = min(end_idx, i + int(0.14 * feat_sr))
            bi = i + int(np.argmax(full_raw[i:j_pk]))
            pk_val = float(full_raw[bi])
            if pk_val >= prev_med * 1.9 and pk_val >= raw_floor * 1.35:
                t_pk = bi / feat_sr
                if not in_roll_fn(t_pk):
                    peaks.append(t_pk)
                i = bi + min_dist
                continue
        i += 2

    if not peaks:
        return []

    out: list[tuple[float, float]] = []
    for k, tp in enumerate(peaks):
        bi = int(round(tp * feat_sr))
        next_t = peaks[k + 1] if k + 1 < len(peaks) else first_loud_t
        cap_t = min(tp + 1.85, next_t - 0.14)
        dur = 0.0
        if cap_t - tp >= 0.42:
            pk_mel = float(np.max(mel[bi : min(end_idx, bi + int(0.12 * feat_sr))])) + 1e-5
            thresh = pk_mel * 0.26
            cur = min(end_idx - 1, bi + int(0.08 * feat_sr))
            cap_i = min(end_idx, int(round(cap_t * feat_sr)))
            end_i = cur
            low_run = 0
            while cur < cap_i:
                w_lo = max(0, cur - 8)
                w_hi = min(end_idx, cur + 8)
                if float(np.mean(mel[w_lo:w_hi])) >= thresh:
                    low_run = 0
                    end_i = cur
                else:
                    low_run += 1
                    if low_run >= 12:
                        break
                cur += 1
            d_ring = (end_i / feat_sr) - tp
            if d_ring >= 0.42:
                dur = round(min(1.85, d_ring), 3)
        out.append((round(tp, 4), dur))
    return out


def _pick_flow_lanes(
    n_voices: int,
    t: float,
    role: str,
    pitch_dir: int,            # -1 (ниже), 0 (ровно), +1 (выше)
    last_lanes: list[int],
    last_t: float,
    blocked_lanes: set[int],   # линии с активными зажатыми холдами!
    preferred_dir: int,        # текущее направление лесенки (+1 или -1)
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """
    Эргономичный планировщик пальцев (Hand-Flow Solver):
    - автоматически обходит зажатые якорные холды (blocked_lanes);
    - строит плавные лесенки и повторяемые аккорды без неудобных быстрых джеков;
    - мягко тяготеет кик влево, снейр/лид вправо.
    """
    free = [l for l in range(4) if l not in blocked_lanes]
    if not free:
        return [], preferred_dir
    n_voices = min(n_voices, len(free))
    dt = t - last_t
    last_set = set(last_lanes)

    if n_voices >= 2:
        if n_voices == 2:
            cands = [[0, 3], [1, 2], [0, 2], [1, 3], [2, 3], [0, 1]]
        elif n_voices == 3:
            cands = [[0, 1, 2], [1, 2, 3], [0, 1, 3], [0, 2, 3]]
        else:
            cands = [[0, 1, 2, 3]]
        valid = [c for c in cands if all(l in free for l in c)]
        if not valid:
            return free[:n_voices], preferred_dir

        def _chord_score(c: list[int]) -> float:
            sc = 0.0
            overlap = len(set(c) & last_set)
            if dt < 0.36:
                sc -= overlap * 3.0
            elif dt < 0.65:
                sc -= overlap * 1.1
            if role == "snare" and c in ([1, 2], [2, 3], [1, 3]):
                sc += 1.8
            elif role == "kick" and c in ([0, 3], [0, 2]):
                sc += 1.6
            elif role == "synth" and c in ([0, 3], [1, 2]):
                sc += 1.2
            sc += float(rng.uniform(-0.08, 0.08))
            return sc

        best = max(valid, key=_chord_score)
        return best, -preferred_dir

    anchor = last_lanes[-1] if last_lanes else 1
    best_l = free[0]
    best_sc = -1e9
    for l in free:
        sc = 0.0
        if l in last_set:
            sc -= 5.2 if dt < 0.32 else (1.9 if dt < 0.56 else 0.15)
        step = l - anchor
        if abs(step) == 1:
            sc += 2.2
        elif abs(step) == 2:
            sc += 1.0
        want_dir = pitch_dir if pitch_dir != 0 else preferred_dir
        if step * want_dir > 0:
            sc += 1.4
        if role == "kick" and l in (0, 1):
            sc += 0.95
        elif role in ("snare", "lead") and l in (2, 3):
            sc += 0.95
        elif role == "cowbell" and l in (1, 2):
            sc += 0.6
        sc += float(rng.uniform(-0.06, 0.06))
        if sc > best_sc:
            best_sc = sc
            best_l = l

    new_dir = preferred_dir
    if best_l == 3:
        new_dir = -1
    elif best_l == 0:
        new_dir = 1
    elif best_l != anchor:
        new_dir = 1 if best_l > anchor else -1
    return [best_l], new_dir


def _measure_slot_sustain(
    t_slot: float,
    role: str,
    tonal_sm: np.ndarray,
    kick_sm: np.ndarray,
    kick_on: np.ndarray,
    p90_t: float,
    p90_k: float,
    feat_sr: int,
    end_guard: float,
    bp_match: Optional[dict],
) -> tuple[float, float, str]:
    """
    Оценивает реальную протяжность (sustain_score, raw_hold_dur, sustain_kind) для ноты в момент t_slot.
    Работает со сглаженными огибающими (200 мс), чтобы сайдчейн от бочки не рвал длинные семплы/808.
    """
    n_len = len(tonal_sm)
    s_idx = max(0, min(n_len - 1, int(round(t_slot * feat_sr))))
    atk_hi = min(n_len, s_idx + max(4, int(0.10 * feat_sr)))
    cap_t = min(t_slot + 1.95, end_guard)
    cap_idx = min(n_len, int(round(cap_t * feat_sr)))
    cur0 = min(n_len - 1, s_idx + max(2, int(0.06 * feat_sr)))
    if cap_idx <= cur0 + int(0.32 * feat_sr):
        return 0.0, 0.0, ""

    best_score = 0.0
    best_dur = 0.0
    best_kind = ""

    # 1) Тональный сустейн (синт / пад / вокал-чоп)
    t_pk = float(np.max(tonal_sm[s_idx:atk_hi]))
    t_rel = t_pk / p90_t
    if t_rel >= 0.32 and t_pk > 1e-4:
        thr = max(p90_t * 0.24, t_pk * 0.42)
        cur = cur0
        low_run = 0
        end_i = cur0
        while cur < cap_idx:
            if float(tonal_sm[cur]) >= thr:
                low_run = 0
                end_i = cur
            else:
                low_run += 1
                if low_run >= 10:  # 50 мс спада
                    break
            cur += 1
        d_t = (end_i / feat_sr) - t_slot
        if d_t >= 0.38:
            m_lo = min(end_i - 1, s_idx + int(0.14 * feat_sr))
            m_hi = max(m_lo + 1, end_i - int(0.08 * feat_sr))
            steady = float(np.mean(tonal_sm[m_lo:m_hi])) / (t_pk + 1e-5)
            sc = min(1.5, steady * min(1.2, t_rel) * min(1.3, d_t / 0.70))
            if sc > best_score:
                best_score = sc
                best_dur = d_t
                best_kind = "lead" if (bp_match and int(bp_match.get("anchor_pitch", 55)) >= 62) else "synth"

    # 2) Саб-бас / 808 сустейн
    k_pk = float(np.max(kick_sm[s_idx:atk_hi]))
    k_rel = k_pk / p90_k
    if k_rel >= 0.48 and k_pk > 1e-4 and role in ("kick", "synth"):
        thr_k = max(p90_k * 0.28, k_pk * 0.38)
        rehit_idx = min(cap_idx, s_idx + int(0.14 * feat_sr))
        cur = cur0
        low_run = 0
        end_i = cur0
        while cur < cap_idx:
            if cur >= rehit_idx and float(kick_on[cur]) >= 1.15:
                end_i = max(cur0, cur - int(0.10 * feat_sr))
                break
            if float(kick_sm[cur]) >= thr_k:
                low_run = 0
                end_i = cur
            else:
                low_run += 1
                if low_run >= 8:
                    break
            cur += 1
        d_k = (end_i / feat_sr) - t_slot
        if d_k >= 0.38:
            m_lo = min(end_i - 1, s_idx + int(0.12 * feat_sr))
            m_hi = max(m_lo + 1, end_i - int(0.08 * feat_sr))
            steady_k = float(np.mean(kick_sm[m_lo:m_hi])) / (k_pk + 1e-5)
            sc_k = min(1.5, steady_k * min(1.2, k_rel) * min(1.3, d_k / 0.65))
            if sc_k > best_score:
                best_score = sc_k
                best_dur = d_k
                best_kind = "bass"

    # 3) Обогащение от Spotify basic-pitch (если доступен)
    if bp_match is not None:
        bp_dur = float(bp_match.get("dur", 0.0))
        bp_sus = float(bp_match.get("sustain_mean", 0.0))
        bp_str = float(bp_match.get("strength", 0.0))
        if bp_dur >= 0.38 and bp_sus >= 0.37:
            sc_bp = min(1.5, (bp_sus * 1.15 + bp_str * 0.35) * min(1.3, bp_dur / 0.65))
            if sc_bp > best_score:
                best_score = sc_bp
                best_dur = min(2.05, bp_dur)
                ap = int(bp_match.get("anchor_pitch", 58))
                best_kind = "lead" if ap >= 62 else ("bass" if ap < 50 else "synth")

    return best_score, round(best_dur, 3), best_kind


def _build_v18_groove_notes(
    bp_clusters: list[dict],
    beats: np.ndarray,
    period: float,
    full_rms: np.ndarray,
    band_rms: dict[str, np.ndarray],
    band_onset: dict[str, np.ndarray],
    drum_comb: np.ndarray,
    feat_sr: int,
    duration: float,
    cfg: DifficultyConfig,
    density: float,
    quiet_thresh: float,
    drum_thresh: float,
    parity: int,
    in_roll_fn,
    rng: np.random.Generator,
    first_loud_t: float,
    drop_times: list[float],
    roll_zones: list[tuple[float, float]],
) -> list[BeatNote]:
    """
    Унифицированный генератор грува v18:
    1) Интро-бзззз с фейд-ин backfill (с 1-го цикла) или чистые мелодические семплы.
    2) 1/8-слотовая сетка по 4-дольным тактам с динамическим бюджетом нот и текстурами
       (HOLD_PAD / ANCHOR_GROOVE / PUNCH_BOUNCE / FLOW_RUN).
    3) Память 4-тактовых лупов по косинусному сходству отпечатков тактов.
    4) Эргономичный Hand-Flow Solver с якорными холдами (держишь 1 кнопку, остальными стучишь бит).
    5) Относительная доля холдов (hold_note_ratio) + 4-кнопочный DROP SLAM на реальных дропах.
    """
    start_guard = 0.8
    end_guard = max(start_guard + 1.0, duration - 1.3)
    k_on = band_onset["kick"]
    s_on = band_onset["snare"]
    c_on = band_onset["cowbell"]
    h_on = band_onset["hat"]
    syn_on = band_onset["synth"]
    lead_on = band_onset.get("lead", np.zeros_like(syn_on))
    ks_on = _norm_envelope(np.maximum(k_on, s_on * 0.85))

    syn_r = band_rms["synth"]
    lead_r = band_rms.get("lead", np.zeros_like(syn_r))
    kick_r = band_rms["kick"]
    fr_raw = band_rms.get("_full_raw", full_rms)

    # Сглаженные 200мс огибающие для устойчивого сустейна под сайдчейном
    k_win = max(5, int(0.20 * feat_sr))
    kern = np.ones(k_win, dtype=np.float32) / k_win
    tonal_sm = np.convolve(syn_r + 0.80 * lead_r, kern, mode="same")
    kick_sm = np.convolve(kick_r, kern, mode="same")

    nz_t = tonal_sm[tonal_sm > 1e-4]
    p90_t = max(float(np.percentile(nz_t, 90)) if len(nz_t) > 20 else 1.0, 1e-4)
    nz_k = kick_sm[kick_sm > 1e-4]
    p90_k = max(float(np.percentile(nz_k, 90)) if len(nz_k) > 20 else 1.0, 1e-4)
    nz_e = full_rms[full_rms > 0.02]
    p85_e = max(float(np.percentile(nz_e, 85)) if len(nz_e) > 20 else 0.35, 0.08)
    nz_d = drum_comb[drum_comb > 0.02]
    p50_d = max(float(np.percentile(nz_d, 50)) if len(nz_d) > 20 else 0.15, 0.05)

    # Быстрый поиск ближайшего basic-pitch кластера в ±48 мс
    bp_times = np.asarray([float(c["time"]) for c in bp_clusters], dtype=np.float64) if bp_clusters else np.zeros((0,), dtype=np.float64)

    def _nearest_bp(t_val: float, max_dt: float = 0.048) -> Optional[dict]:
        if len(bp_times) == 0:
            return None
        pos = int(np.searchsorted(bp_times, t_val))
        best_c = None
        best_e = max_dt + 1e-5
        for cand_i in (pos - 1, pos):
            if 0 <= cand_i < len(bp_times):
                err = abs(float(bp_times[cand_i]) - t_val)
                if err < best_e:
                    best_e = err
                    best_c = bp_clusters[cand_i]
        return best_c if best_e <= max_dt else None

    # Параметры под каждую сложность + плотность
    diff_params = {
        "chill":  {"min_gap": 0.68, "budget": (2, 2, 2), "allow_odd": False, "max_chord": 1, "hold_ratio": 0.00, "max_sim_holds": 0, "allow_anchor": False},
        "easy":   {"min_gap": 0.45, "budget": (2, 3, 4), "allow_odd": False, "max_chord": 2, "hold_ratio": 0.18, "max_sim_holds": 1, "allow_anchor": False},
        "normal": {"min_gap": 0.24, "budget": (3, 4, 5), "allow_odd": True,  "max_chord": 2, "hold_ratio": 0.34, "max_sim_holds": 1, "allow_anchor": True},
        "hard":   {"min_gap": 0.16, "budget": (4, 6, 7), "allow_odd": True,  "max_chord": 3, "hold_ratio": 0.36, "max_sim_holds": 2, "allow_anchor": True},
        "chaos":  {"min_gap": 0.12, "budget": (5, 7, 8), "allow_odd": True,  "max_chord": 4, "hold_ratio": 0.32, "max_sim_holds": 2, "allow_anchor": True},
    }[cfg.key]

    min_gap = float(diff_params["min_gap"])
    b_lo, b_mid, b_hi = diff_params["budget"]
    allow_odd = bool(diff_params["allow_odd"])
    max_chord = int(diff_params["max_chord"])
    target_hold_ratio = float(diff_params["hold_ratio"])
    max_sim_holds = int(diff_params["max_sim_holds"])
    allow_anchor = bool(diff_params["allow_anchor"])

    if density <= 0.65:
        b_lo = max(1, b_lo // 2)
        b_mid = max(2, b_mid // 2)
        b_hi = max(2, b_hi // 2)
        allow_odd = False
        min_gap = max(min_gap, 0.52)
    elif density >= 1.35:
        b_lo = min(8, b_lo + 1)
        b_mid = min(8, b_mid + 2)
        b_hi = min(8, b_hi + 2)
        allow_odd = True
        min_gap = max(0.12, min_gap * 0.78)

    events: list[dict] = []
    active_holds: dict[int, float] = {}   # lane -> hold_end_s
    last_lanes: list[int] = [0]
    last_t: float = -10.0
    pref_dir: int = 1
    prev_pitch: Optional[int] = None

    # ── ЭТАП 1: ИНТРО ДО ПЕРВОГО ГРОМКОГО БИТА ────────────────────────────────
    intro_end_t = 0.0
    if first_loud_t >= 4.0:
        buzz_holds: list[tuple[float, float, list[int]]] = []
        if cfg.key != "chill":
            buzz_holds = _detect_intro_buzz_holds(
                band_rms, band_onset, bp_clusters, feat_sr, first_loud_t, period,
                beats=beats, parity=parity, diff_key=cfg.key,
            )
            if buzz_holds and roll_zones:
                roll_zones[:] = [
                    (zs, ze) for zs, ze in roll_zones
                    if not any(bt0 <= zs + 0.18 and bt0 + bdur >= zs + 0.25 for bt0, bdur, _ in buzz_holds)
                ]
                in_roll_fn = lambda tv: any(zs - 0.08 <= tv <= ze + 0.05 for zs, ze in roll_zones)

        if buzz_holds:
            for bt0, bdur, blanes in buzz_holds:
                b_end = min(bt0 + bdur, first_loud_t - 0.24)
                eff_d = round(b_end - bt0, 3)
                if eff_d < 0.42:
                    continue
                events.append({
                    "time": round(bt0, 4),
                    "lanes": list(blanes),
                    "is_accent": True,
                    "role": "synth",
                    "duration": eff_d,
                    "sustain_kind": "lead",
                    "sustain_score": 1.4,
                    "locked_hold": True,
                })
                last_lanes = list(blanes)
                last_t = bt0
                intro_end_t = max(intro_end_t, bt0 + eff_d)
        else:
            # Чистый мелодический семпл в интро (например, колокольчики/пианино Caramel)
            intro_cls = [
                cl for cl in bp_clusters
                if start_guard <= float(cl["time"]) < first_loud_t - 0.18
                and float(cl.get("strength", 0.0)) >= 0.58
            ]
            pc_cnt: dict[int, int] = {}
            for cl in intro_cls:
                pc = int(cl.get("anchor_pitch", 60)) % 12
                pc_cnt[pc] = pc_cnt.get(pc, 0) + 1
            has_mel_intro = len(intro_cls) >= 3 and (
                max(pc_cnt.values(), default=0) >= 2 or any(int(c.get("distinct_pcs", 1)) >= 2 for c in intro_cls)
            )
            if has_mel_intro:
                for cl in intro_cls:
                    ct = float(cl["time"])
                    if in_roll_fn(ct) or ct - last_t < max(0.36, min_gap):
                        continue
                    i_f = max(0, min(len(fr_raw) - 1, int(round(ct * feat_sr))))
                    if float(fr_raw[i_f]) < 0.008:
                        continue
                    ap = int(cl.get("anchor_pitch", 60))
                    pdir = 0 if prev_pitch is None else (1 if ap > prev_pitch + 1 else (-1 if ap < prev_pitch - 1 else 0))
                    prev_pitch = ap
                    nv = 2 if (int(cl.get("distinct_pcs", 1)) >= 2 and max_chord >= 2 and cfg.key != "easy") else 1
                    lanes, pref_dir = _pick_flow_lanes(nv, ct, "synth", pdir, last_lanes, last_t, set(), pref_dir, rng)
                    if not lanes:
                        continue
                    cdur = float(cl.get("dur", 0.0))
                    csus = float(cl.get("sustain_mean", 0.0))
                    hdur = round(min(1.85, cdur), 3) if (cfg.key != "chill" and cdur >= 0.38 and csus >= 0.37) else 0.0
                    events.append({
                        "time": round(ct, 4),
                        "lanes": lanes,
                        "is_accent": bool(nv >= 2 or float(cl.get("strength", 0.0)) >= 0.72),
                        "role": "synth",
                        "duration": hdur,
                        "sustain_kind": ("lead" if ap >= 62 else "synth") if hdur > 0 else "",
                        "sustain_score": 1.1 if hdur > 0 else 0.2,
                        "locked_hold": hdur > 0,
                    })
                    last_lanes = lanes
                    last_t = ct
                    intro_end_t = max(intro_end_t, ct + 0.25)
            elif cfg.key != "chill":
                # Фолбэк на спектральный детектор интро-колокольчиков (если basic-pitch недоступен)
                for tp, ring_d in _detect_intro_sample_notes(full_rms, band_rms, feat_sr, first_loud_t, in_roll_fn):
                    if tp - last_t < max(0.40, min_gap):
                        continue
                    lanes, pref_dir = _pick_flow_lanes(1, tp, "synth", 0, last_lanes, last_t, set(), pref_dir, rng)
                    if not lanes:
                        continue
                    hdur = ring_d if ring_d >= 0.38 else 0.0
                    events.append({
                        "time": round(tp, 4),
                        "lanes": lanes,
                        "is_accent": True,
                        "role": "synth",
                        "duration": hdur,
                        "sustain_kind": "synth" if hdur > 0 else "",
                        "sustain_score": 1.1 if hdur > 0 else 0.1,
                        "locked_hold": hdur > 0,
                    })
                    last_lanes = lanes
                    last_t = tp
                    intro_end_t = max(intro_end_t, tp + 0.25)

    # ── ЭТАП 2: 4-ДОЛЬНЫЕ ТАКТЫ + 1/8 СЛОТЫ + ПАМЯТЬ ЛУПОВ + HAND-FLOW ────────
    # Собираем валидные 4-дольные такты (без перепрыгивания через длинные паузы смены бита)
    bars_idx: list[int] = []
    n_b = len(beats)
    bi = parity
    while bi <= n_b - 4:
        b0 = float(beats[bi])
        if b0 < max(start_guard, intro_end_t - 0.15):
            bi += 2
            continue
        if b0 > end_guard:
            break
        # Проверяем, что внутри такта нет гигантской паузы между сегментами
        gaps = [float(beats[bi + k + 1] - beats[bi + k]) for k in range(3)]
        if max(gaps) > 1.85 or min(gaps) < 0.20:
            bi += 1
            continue
        bars_idx.append(bi)
        bi += 4

    # Хвост (последние 1–3 доли после последнего полного 4-дольного такта)
    tail_start_bi = (bars_idx[-1] + 4) if bars_idx else parity

    # Строим 32-мерные отпечатки тактов для памяти повторяющихся квадратов
    bar_fps: list[np.ndarray] = []
    for b_start in bars_idx:
        t0 = float(beats[b_start])
        t4 = float(beats[b_start + 4]) if (b_start + 4) < n_b else (float(beats[b_start + 3]) + period)
        vec: list[float] = []
        for s in range(8):
            ts = t0 + (t4 - t0) * (s / 8.0)
            te = t0 + (t4 - t0) * ((s + 1) / 8.0)
            i0 = max(0, min(len(k_on) - 1, int(ts * feat_sr)))
            i1 = max(i0 + 1, min(len(k_on), int(te * feat_sr)))
            vec.extend([
                float(np.max(k_on[i0:i1])),
                float(np.max(s_on[i0:i1])),
                float(np.mean(syn_r[i0:i1])),
                float(np.mean(lead_r[i0:i1])),
            ])
        arr = np.asarray(vec, dtype=np.float32)
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-5:
            arr /= nrm
        bar_fps.append(arr)

    bar_memory: list[Optional[dict]] = []  # сохранённые паттерны для каждого такта

    for bar_k, b_start in enumerate(bars_idx):
        t0 = float(beats[b_start])
        t_end = float(beats[b_start + 4]) if (b_start + 4) < n_b else (float(beats[b_start + 3]) + period)
        if t0 > end_guard:
            break

        i_b0 = max(0, min(len(full_rms) - 1, int(t0 * feat_sr)))
        i_b1 = max(i_b0 + 1, min(len(full_rms), int(t_end * feat_sr)))
        bar_e = float(np.mean(full_rms[i_b0:i_b1]))
        bar_d = float(np.mean(drum_comb[i_b0:i_b1]))
        bar_raw = float(np.mean(fr_raw[i_b0:i_b1]))

        # Пропускаем мёртвые разговорные паузы / скиты
        if bar_raw < 0.008 or (bar_e < quiet_thresh * 0.72 and bar_d < drum_thresh):
            bar_memory.append(None)
            continue

        # Текстура такта (HOLD_PAD / ANCHOR_GROOVE / FLOW_RUN / PUNCH_BOUNCE)
        t_seg = tonal_sm[i_b0:i_b1]
        k_seg = kick_sm[i_b0:i_b1]
        t_p90 = float(np.percentile(t_seg, 90)) + 1e-5
        t_sus = float(np.percentile(t_seg, 35)) / t_p90
        t_lvl = float(np.mean(t_seg)) / p90_t
        k_p90 = float(np.percentile(k_seg, 90)) + 1e-5
        k_sus = float(np.percentile(k_seg, 35)) / k_p90
        k_lvl = float(np.mean(k_seg)) / p90_k

        # Оцениваем 8 полудолей (1/8 слотов) внутри 4-дольного такта
        slots: list[dict] = []
        for s in range(8):
            q = s // 2
            if s % 2 == 0:
                ts = float(beats[b_start + q])
                if bar_e >= quiet_thresh:
                    sn = _snap_to_onset(ts, k_on, feat_sr, max_shift_s=0.035, min_strength=0.65)
                    if abs(sn - ts) < 0.004:
                        sn = _snap_to_onset(ts, ks_on, feat_sr, max_shift_s=0.032, min_strength=0.60)
                    ts = sn
            else:
                b_a = float(beats[b_start + q])
                b_b = float(beats[b_start + q + 1]) if (b_start + q + 1) < n_b else (b_a + period)
                ts = 0.5 * (b_a + b_b)
                sn = _snap_to_onset(ts, ks_on, feat_sr, max_shift_s=0.032, min_strength=0.58)
                ts = sn

            i_c = max(0, min(len(k_on) - 1, int(round(ts * feat_sr))))
            lo_w = max(0, i_c - max(2, int(0.035 * feat_sr)))
            hi_w = min(len(k_on), i_c + max(3, int(0.035 * feat_sr)))
            kv = float(np.max(k_on[lo_w:hi_w]))
            sv = float(np.max(s_on[lo_w:hi_w]))
            cv = float(np.max(c_on[lo_w:hi_w]))
            hv = float(np.max(h_on[lo_w:hi_w]))
            mv = max(float(np.max(syn_on[lo_w:hi_w])), float(np.max(lead_on[lo_w:hi_w])))
            loc_e = float(np.mean(full_rms[max(0, i_c - 20) : min(len(full_rms), i_c + 20)]))
            loc_d = float(np.mean(drum_comb[max(0, i_c - 20) : min(len(drum_comb), i_c + 20)]))
            bp_m = _nearest_bp(ts, max_dt=0.048)
            bp_str = float(bp_m.get("strength", 0.0)) if bp_m else 0.0
            bp_pcs = int(bp_m.get("distinct_pcs", 1)) if bp_m else 1
            if bp_m:
                mv = max(mv, bp_str * (1.25 if bp_pcs >= 2 else 0.90))

            # Фильтр тихих/разговорных участков внутри такта
            in_loud = (loc_e >= quiet_thresh and loc_d >= drum_thresh)
            if not in_loud:
                if float(fr_raw[i_c]) < 0.008:
                    active = False
                elif bp_m and ((bp_pcs >= 2 and bp_str >= 0.68) or (float(bp_m.get("dur", 0.0)) >= 0.45 and bp_str >= 0.60)):
                    active = True
                elif bar_e >= quiet_thresh and (kv >= 0.65 or sv >= 0.65):
                    active = True
                else:
                    active = False
            else:
                active = True

            if ts < start_guard or ts > end_guard or in_roll_fn(ts):
                active = False

            grid_bonus = (0.45 if s in (0, 4) else 0.32) if (s % 2 == 0) else 0.0
            sal = 1.0 * kv + 1.15 * sv + 0.85 * mv + 0.30 * cv + 0.15 * hv + grid_bonus
            role = _classify_frame_role(i_c, band_rms, band_onset, feat_sr, is_sub=(s % 2 == 1), is_accent=(s in (0, 4)))
            if s in (2, 6) and sv >= 0.48:
                role = "snare"
            elif s in (0, 4) and kv >= 0.45 and role == "hat":
                role = "kick"

            sus_sc, sus_dur, sus_kind = _measure_slot_sustain(
                ts, role, tonal_sm, kick_sm, k_on, p90_t, p90_k, feat_sr, end_guard, bp_m
            )
            slots.append({
                "s": s, "t": round(ts, 4), "active": active, "sal": sal,
                "k": kv, "sn": sv, "m": mv, "loc_e": loc_e,
                "role": role, "bp": bp_m, "bp_pcs": bp_pcs,
                "sus_sc": sus_sc, "sus_dur": sus_dur, "sus_kind": sus_kind,
            })

        even_sals = [sl["sal"] for sl in slots if sl["s"] % 2 == 0 and sl["active"]]
        odd_sals = [sl["sal"] for sl in slots if sl["s"] % 2 == 1 and sl["active"]]
        mean_ev = float(np.mean(even_sals)) if even_sals else 0.1
        mean_od = float(np.mean(odd_sals)) if odd_sals else 0.0

        if t_sus >= 0.56 and t_lvl >= 0.44 and bar_d < p50_d * 0.85:
            texture = "HOLD_PAD"
        elif (t_sus >= 0.50 and t_lvl >= 0.42) or (k_sus >= 0.48 and k_lvl >= 0.56):
            texture = "ANCHOR_GROOVE"
        elif bar_e >= p85_e * 0.88 and mean_od >= mean_ev * 0.58 and allow_odd:
            texture = "FLOW_RUN"
        else:
            texture = "PUNCH_BOUNCE"

        # Проверяем, совпадает ли этот такт с недавним квадратом (память 4-тактовых лупов!)
        matched_mem = None
        mirror_mem = False
        near_drop = any(abs(dt_d - t0) < 1.5 for dt_d in drop_times)
        if not near_drop:
            best_sim = 0.0
            best_m = None
            best_off = 0
            for off in (4, 2, 8, 1):
                pk = bar_k - off
                if 0 <= pk < len(bar_memory) and bar_memory[pk] is not None:
                    sim = float(np.dot(bar_fps[bar_k], bar_fps[pk]))
                    if sim >= 0.88 and sim > best_sim:
                        best_sim = sim
                        best_m = bar_memory[pk]
                        best_off = off
            if best_m is not None:
                matched_mem = best_m
                # Лёгкое зеркалирование на 2-м/4-м повторении при неидентичном схождении (чтобы руки не скучали)
                mirror_mem = (best_off in (2, 4) and best_sim < 0.96 and (bar_k % 2 == 1))

        bar_record: list[dict] = []

        if matched_mem is not None:
            for m_ev in matched_mem["items"]:
                sl = slots[m_ev["s"]]
                if not sl["active"]:
                    continue
                t_ev = sl["t"]
                if t_ev - last_t < min_gap:
                    continue
                lanes = [(3 - l) for l in m_ev["lanes"]] if mirror_mem else list(m_ev["lanes"])
                lanes = sorted(set(lanes))[:max_chord]
                # Убираем заблокированные линии из активных холдов
                active_holds = {l: te for l, te in active_holds.items() if te > t_ev + 0.06}
                lanes = [l for l in lanes if l not in active_holds]
                if not lanes:
                    continue
                hdur = m_ev["duration"] if cfg.key != "chill" else 0.0
                if hdur >= 0.38 and len(active_holds) < max_sim_holds:
                    for l in lanes:
                        active_holds[l] = t_ev + hdur
                else:
                    hdur = 0.0
                ev_obj = {
                    "time": t_ev,
                    "lanes": lanes,
                    "is_accent": m_ev["is_accent"],
                    "role": sl["role"],
                    "duration": hdur,
                    "sustain_kind": m_ev["sustain_kind"] if hdur > 0 else "",
                    "sustain_score": sl["sus_sc"],
                    "locked_hold": bool(m_ev.get("is_anchor") and hdur > 0),
                }
                events.append(ev_obj)
                bar_record.append({
                    "s": m_ev["s"], "lanes": lanes, "is_accent": m_ev["is_accent"],
                    "duration": hdur, "sustain_kind": ev_obj["sustain_kind"], "is_anchor": ev_obj["locked_hold"],
                })
                last_lanes = lanes
                last_t = t_ev
            bar_memory.append({"items": bar_record} if bar_record else None)
            continue

        # ── Новая генерация для этого 4-дольного такта ────────────────────────
        e_rel = bar_e / max(p85_e, 0.05)
        if texture == "HOLD_PAD":
            budget = b_lo
        elif e_rel >= 0.85 or texture == "FLOW_RUN":
            budget = b_hi
        elif e_rel >= 0.55:
            budget = b_mid
        else:
            budget = b_lo

        # Отбираем лучшие слоты в рамках бюджета такта
        if cfg.key == "chill":
            cand_slots = [sl for sl in slots if sl["active"] and sl["s"] in (0, 4)]
        elif not allow_odd:
            cand_slots = [sl for sl in slots if sl["active"] and sl["s"] % 2 == 0]
        else:
            # На normal нечётные (1/8) слоты пускаем только на реально сильной атаке бочки/снейра/мелодии
            odd_thr = 1.05 if cfg.key == "normal" else (0.78 if cfg.key == "hard" else 0.55)
            cand_slots = [
                sl for sl in slots
                if sl["active"] and (sl["s"] % 2 == 0 or max(sl["k"], sl["sn"], sl["m"]) >= odd_thr)
            ]

        chosen_slots = sorted(
            sorted(cand_slots, key=lambda x: x["sal"], reverse=True)[:budget],
            key=lambda x: x["s"],
        )

        for sl in chosen_slots:
            t_ev = sl["t"]
            if t_ev - last_t < min_gap:
                continue
            active_holds = {l: te for l, te in active_holds.items() if te > t_ev + 0.06}
            blocked = set(active_holds.keys())
            if len(blocked) >= 4:
                continue

            # Если на normal сейчас держится 2-кнопочный аккорд-холд — не душим игрока лишними тапами
            if cfg.key == "normal" and len(blocked) >= 2:
                continue

            s_i = sl["s"]
            is_downbeat = (s_i in (0, 4))
            is_backbeat = (s_i in (2, 6))
            bp_m = sl["bp"]
            pdir = 0
            if bp_m is not None:
                ap = int(bp_m.get("anchor_pitch", 58))
                if prev_pitch is not None:
                    pdir = 1 if ap > prev_pitch + 1 else (-1 if ap < prev_pitch - 1 else 0)
                prev_pitch = ap

            # Определяем, будет ли этот слот ЯКОРНЫМ ХОЛДОМ (Anchor Hold)
            make_anchor_hold = (
                allow_anchor
                and is_downbeat
                and len(active_holds) < max_sim_holds
                and sl["sus_dur"] >= 0.58
                and sl["sus_sc"] >= 0.55
                and texture in ("HOLD_PAD", "ANCHOR_GROOVE")
            )

            # Определяем число кнопок (аккорд vs одиночная)
            if max_chord == 1 or len(blocked) >= 3:
                nv = 1
            elif make_anchor_hold and texture == "HOLD_PAD" and max_chord >= 2 and len(blocked) == 0:
                nv = 2
            elif make_anchor_hold:
                nv = 1  # 1 якорная кнопка -> 3 свободных пальца для отстукивания бита!
            elif bp_m and sl["bp_pcs"] >= 3 and max_chord >= 3 and len(blocked) == 0:
                nv = 3
            elif (
                (is_backbeat and sl["sn"] >= 0.85 and bar_e >= p85_e * 0.65)
                or (is_downbeat and sl["k"] >= 1.05 and bar_k % 2 == 0)
                or (bp_m and sl["bp_pcs"] >= 2 and float(bp_m.get("strength", 0.0)) >= 0.64)
            ) and max_chord >= 2 and len(blocked) <= 1:
                nv = 2
            else:
                nv = 1

            lanes, pref_dir = _pick_flow_lanes(
                nv, t_ev, sl["role"], pdir, last_lanes, last_t, blocked, pref_dir, rng
            )
            if not lanes:
                continue

            hdur = 0.0
            skind = ""
            if make_anchor_hold:
                raw_end = min(t_ev + sl["sus_dur"], t_end - 0.12 if s_i == 0 else t_ev + 2.0 * period - 0.12)
                snap_end = _snap_hold_end(t_ev, raw_end, beats, period, max_shift_s=0.085)
                hdur = round(snap_end - t_ev, 3)
                if hdur >= 0.42:
                    skind = sl["sus_kind"] or ("bass" if sl["role"] == "kick" else "lead")
                    for l in lanes:
                        active_holds[l] = t_ev + hdur
                else:
                    hdur = 0.0

            is_acc = bool(is_downbeat or nv >= 2 or (is_backbeat and sl["sn"] >= 0.80))
            ev_obj = {
                "time": t_ev,
                "lanes": lanes,
                "is_accent": is_acc,
                "role": sl["role"],
                "duration": hdur,
                "sustain_kind": skind,
                "sustain_score": sl["sus_sc"],
                "cand_dur": sl["sus_dur"],
                "cand_kind": sl["sus_kind"],
                "locked_hold": hdur > 0.0,
            }
            events.append(ev_obj)
            bar_record.append({
                "s": s_i, "lanes": lanes, "is_accent": is_acc,
                "duration": hdur, "sustain_kind": skind, "is_anchor": hdur > 0.0,
            })
            last_lanes = lanes
            last_t = t_ev

        bar_memory.append({"items": bar_record} if bar_record else None)

    # Хвостовые доли после последнего полного такта
    for bi_t in range(tail_start_bi, n_b):
        bt_f = float(beats[bi_t])
        if bt_f < max(start_guard, last_t + min_gap) or bt_f > end_guard or in_roll_fn(bt_f):
            continue
        i_c = max(0, min(len(full_rms) - 1, int(round(bt_f * feat_sr))))
        if float(full_rms[i_c]) < quiet_thresh or float(drum_comb[i_c]) < drum_thresh:
            continue
        role = _classify_frame_role(i_c, band_rms, band_onset, feat_sr)
        lanes, pref_dir = _pick_flow_lanes(1, bt_f, role, 0, last_lanes, last_t, set(), pref_dir, rng)
        if lanes:
            events.append({
                "time": round(bt_f, 4),
                "lanes": lanes,
                "is_accent": ((bi_t - parity) % 2 == 0),
                "role": role,
                "duration": 0.0,
                "sustain_kind": "",
                "sustain_score": 0.0,
                "locked_hold": False,
            })
            last_lanes = lanes
            last_t = bt_f

    # Фолбэк для сверхтихих треков
    if len(events) < 8 and duration > 5.0:
        t_fb = 2.0
        fb_i = 0
        while t_fb < duration - 1.5:
            events.append({
                "time": round(t_fb, 4),
                "lanes": [fb_i % 4],
                "is_accent": (fb_i % 2 == 0),
                "role": "kick" if fb_i % 2 == 0 else "snare",
                "duration": 0.0,
                "sustain_kind": "",
                "sustain_score": 0.0,
                "locked_hold": False,
            })
            t_fb += max(period, 0.55 if cfg.key == "chill" else period)
            fb_i += 1

    events.sort(key=lambda e: e["time"])

    # ── ЭТАП 3: ОТНОСИТЕЛЬНЫЙ HOLD_NOTE_RATIO (КАК В MAPPERATORINATOR) ────────
    if target_hold_ratio > 0.0 and events and max_sim_holds > 0:
        target_cnt = int(round(len(events) * target_hold_ratio))
        cur_holds = sum(1 for e in events if e["duration"] >= 0.38)
        if cur_holds < target_cnt:
            cands = [
                (i, float(e.get("sustain_score", 0.0)))
                for i, e in enumerate(events)
                if e["duration"] < 0.38
                and float(e.get("sustain_score", 0.0)) >= 0.30
                and float(e.get("cand_dur", 0.0)) >= 0.38
            ]
            cands.sort(key=lambda x: x[1], reverse=True)
            for idx_e, _sc in cands:
                if cur_holds >= target_cnt:
                    break
                ev = events[idx_e]
                t_e = ev["time"]
                # Проверяем ограничение на число одновременных холдов
                sim_now = sum(
                    1 for oe in events
                    if oe["duration"] >= 0.38 and oe["time"] <= t_e < (oe["time"] + oe["duration"] - 0.04)
                )
                if sim_now >= max_sim_holds:
                    continue
                # Ищем следующую ноту в тех же линиях
                next_same = end_guard
                for j in range(idx_e + 1, len(events)):
                    if any(ln in events[j]["lanes"] for ln in ev["lanes"]):
                        next_same = events[j]["time"]
                        break
                raw_end = min(t_e + float(ev.get("cand_dur", 0.0)), next_same - 0.12)
                snap_end = _snap_hold_end(t_e, raw_end, beats, period, max_shift_s=0.085)
                snap_end = min(snap_end, next_same - 0.12)
                dur = round(snap_end - t_e, 3)
                if dur >= 0.38:
                    ev["duration"] = dur
                    ev["sustain_kind"] = str(ev.get("cand_kind") or ("bass" if ev["role"] == "kick" else "synth"))
                    cur_holds += 1
        elif cur_holds > int(target_cnt * 1.40):
            # Убираем самые слабые незафиксированные холды, чтобы не перегружать карту
            demote = [
                (i, float(e.get("sustain_score", 0.0)))
                for i, e in enumerate(events)
                if e["duration"] >= 0.38 and not e.get("locked_hold")
            ]
            demote.sort(key=lambda x: x[1])
            for idx_e, _ in demote:
                if cur_holds <= int(target_cnt * 1.25):
                    break
                events[idx_e]["duration"] = 0.0
                events[idx_e]["sustain_kind"] = ""
                cur_holds -= 1

    # ── ЭТАП 4: 4-КНОПОЧНЫЙ DROP SLAM НА КАЖДОМ РЕАЛЬНОМ ДРОПЕ ────────────────
    if drop_times and cfg.key in ("normal", "hard", "chaos"):
        for dt_drop in drop_times:
            if dt_drop < max(start_guard + 1.0, 2.5) or dt_drop > duration - 12.0:
                continue
            loc_per = period
            if len(beats) >= 2:
                bi_d = int(np.searchsorted(beats, dt_drop))
                if 0 < bi_d < len(beats):
                    cand_p = float(beats[bi_d] - beats[bi_d - 1])
                    if 0.30 <= cand_p <= 1.50:
                        loc_per = cand_p
            hold_len = round(min(1.25, max(0.75, 1.0 * loc_per)), 3)
            events = [
                ev for ev in events
                if not (dt_drop - 0.25 <= ev["time"] <= dt_drop + hold_len - 0.05)
            ]
            events.append({
                "time": round(float(dt_drop), 4),
                "lanes": [0, 1, 2, 3],
                "is_accent": True,
                "role": "synth",
                "duration": hold_len,
                "sustain_kind": "chord",
                "sustain_score": 1.5,
                "locked_hold": True,
            })
        events.sort(key=lambda e: e["time"])

    # ── ЭТАП 5: ФИНАЛЬНАЯ СБОРКА BeatNote И ОБРЕЗКА ХВОСТОВ ПО ЛИНИЯМ ─────────
    notes: list[BeatNote] = []
    chord_counter = 1
    note_id = 0
    for i, ev in enumerate(events):
        lanes = sorted(set(int(l) for l in ev["lanes"] if 0 <= int(l) < 4))
        if not lanes:
            continue
        dur = float(ev["duration"]) if cfg.key != "chill" else 0.0
        skind = str(ev["sustain_kind"]) if dur > 0.0 else ""
        if dur > 0.0:
            next_block = duration
            for j in range(i + 1, len(events)):
                if any(ln in events[j]["lanes"] for ln in lanes):
                    next_block = events[j]["time"]
                    break
            raw_end = min(ev["time"] + dur, next_block - 0.10)
            snapped_end = _snap_hold_end(ev["time"], raw_end, beats, period, max_shift_s=0.085)
            snapped_end = min(snapped_end, next_block - 0.10)
            dur = round(snapped_end - ev["time"], 3)
            if dur < 0.38:
                dur = 0.0
                skind = ""

        cid = -1
        if len(lanes) >= 2:
            cid = chord_counter
            chord_counter += 1
        for ln in lanes:
            notes.append(BeatNote(
                id=note_id,
                time=round(float(ev["time"]), 4),
                lane=ln,
                is_accent=bool(ev["is_accent"]),
                chord_id=cid,
                role=str(ev["role"]),
                duration=dur,
                sustain_kind=skind,
            ))
            note_id += 1
    return notes


# ══════════════════════════════════════════════════════════════════════════════
#  ТОЧКА ВХОДА: ПОСТРОЕНИЕ И КЭШИРОВАНИЕ BeatChart
# ══════════════════════════════════════════════════════════════════════════════
def build_beat_chart(
    inst_path: Path,
    track_hash: str,
    diff_key: str = "normal",
    cache_dir: Optional[Path] = None,
    density: float = 1.0,
    use_osu: bool = True,
) -> BeatChart:
    """Строит или мгновенно загружает из кэша чарт нот + bass_env + role_timeline."""
    cfg = DIFFICULTIES.get(diff_key, DIFFICULTIES["normal"])
    density = max(0.5, min(2.0, float(density)))
    d_tag = f"{int(round(density * 100))}"
    feat_sr = 200
    bass_sr = 100
    role_sr = 25

    cache_file: Optional[Path] = None
    if cache_dir is not None and track_hash:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{track_hash}_chart_{cfg.key}_d{d_tag}_{CHART_CACHE_VER}.json"

    osu_file = _find_osu_file(inst_path, track_hash, cache_dir, diff_key=cfg.key) if use_osu else None
    osu_mtime = osu_file.stat().st_mtime if osu_file else 0.0

    # 1. Мгновенная проверка JSON-кэша (инвалидируется, если появился/обновился .osu)
    if cache_file and cache_file.exists():
        try:
            cache_mtime = cache_file.stat().st_mtime
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            want_src = "osu" if osu_file else "v18"
            if "bass_env_u8" in raw and raw.get("source", "v18") == want_src and cache_mtime >= osu_mtime:
                notes = [BeatNote(**n) for n in raw["notes"]]
                rz = [(float(z[0]), float(z[1])) for z in raw.get("roll_zones", [])]
                return BeatChart(
                    bpm=float(raw["bpm"]),
                    duration=float(raw.get("duration", 0.0)),
                    notes=notes,
                    bass_env=_decode_env_u8(raw["bass_env_u8"]),
                    env_sr=int(raw.get("env_sr", bass_sr)),
                    role_timeline=str(raw.get("role_timeline", "")),
                    role_sr=int(raw.get("role_sr", role_sr)),
                    roll_zones=rz,
                    source=str(raw.get("source", "auto")),
                )
        except Exception:
            pass

    # 2. Общие DSP-признаки трека (кэш v5)
    feats = _load_or_extract_features(
        inst_path, track_hash, cache_dir, feat_sr=feat_sr, bass_sr=bass_sr, role_sr=role_sr
    )
    full_rms = feats["full_rms"]
    bass_env = feats["bass_env"]
    band_rms = feats["band_rms"]
    band_onset = feats["band_onset"]
    duration = feats["duration"]
    bpm = feats["bpm"]
    beats = feats["beats"]
    drum_comb = feats["drum_comb"]
    role_timeline = feats["role_timeline"]
    roll_zones = list(feats["roll_zones"])
    drop_times = list(feats.get("drop_times", []))
    period = 60.0 / max(40.0, bpm)

    # 3. Если рядом или в кэше есть 4K .osu — используем его (с адаптацией сложности)
    chart_source = "v18"
    notes: list[BeatNote] = []
    if osu_file is not None:
        osu_notes = load_osu_4k_notes(
            osu_file,
            diff_key=cfg.key,
            density=density,
            role_timeline=role_timeline,
            role_sr=role_sr,
        )
        if len(osu_notes) >= 8:
            notes = osu_notes
            chart_source = "osu"
            roll_zones = []  # в .osu-карте ритм уже выстроен автором/нейросетью

    # 4. Иначе — локальный музыкальный движок v18
    if not notes:
        nonzero = full_rms[full_rms > 0.02]
        p18_e = float(np.percentile(nonzero, 18)) if len(nonzero) > 20 else 0.04
        p75_e = float(np.percentile(nonzero, 75)) if len(nonzero) > 20 else 0.20
        quiet_thresh = max(0.03, min(0.18, max(p18_e, p75_e * 0.45)))
        nz_drum = drum_comb[drum_comb > 0.02]
        drum_thresh = float(np.percentile(nz_drum, 18)) * 0.28 if len(nz_drum) > 20 else 0.02

        start_guard = 1.6
        end_guard = max(start_guard + 1.0, duration - 1.5)

        even_s = sum(
            float(band_onset["snare"][max(0, min(len(full_rms) - 1, int(round(bt * feat_sr))))])
            for i, bt in enumerate(beats) if i % 2 == 0 and start_guard <= bt <= end_guard
        )
        odd_s = sum(
            float(band_onset["snare"][max(0, min(len(full_rms) - 1, int(round(bt * feat_sr))))])
            for i, bt in enumerate(beats) if i % 2 == 1 and start_guard <= bt <= end_guard
        )
        snare_parity = 0 if even_s >= odd_s else 1
        parity = 1 - snare_parity

        seed_int = int(hashlib.md5(f"{track_hash}:{cfg.key}:{d_tag}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed_int)

        def _in_roll_zone(t_val: float) -> bool:
            return any(zs - 0.08 <= t_val <= ze + 0.05 for zs, ze in roll_zones)

        loud_idx = np.where(full_rms >= max(0.16, quiet_thresh * 1.4))[0]
        first_loud_t = float(loud_idx[0] / feat_sr) if len(loud_idx) else duration
        if len(loud_idx):
            for cand_i in loud_idx[::10]:
                w_end = min(len(full_rms), int(cand_i) + feat_sr * 2)
                if float(np.mean(full_rms[int(cand_i) : w_end])) >= max(0.14, quiet_thresh * 1.2):
                    first_loud_t = float(cand_i / feat_sr)
                    break

        bp_clusters: list[dict] = []
        try:
            import midi_mapper
            if midi_mapper.is_available():
                bp_clusters = midi_mapper.transcribe_basic_pitch_clusters(inst_path, track_hash, cache_dir=cache_dir)
        except Exception:
            bp_clusters = []

        notes = _build_v18_groove_notes(
            bp_clusters=bp_clusters,
            beats=beats,
            period=period,
            full_rms=full_rms,
            band_rms=band_rms,
            band_onset=band_onset,
            drum_comb=drum_comb,
            feat_sr=feat_sr,
            duration=duration,
            cfg=cfg,
            density=density,
            quiet_thresh=quiet_thresh,
            drum_thresh=drum_thresh,
            parity=parity,
            in_roll_fn=_in_roll_zone,
            rng=rng,
            first_loud_t=first_loud_t,
            drop_times=drop_times,
            roll_zones=roll_zones,
        )

    if cache_file:
        try:
            payload = {
                "source": chart_source,
                "bpm": round(bpm, 2),
                "duration": round(duration, 3),
                "env_sr": bass_sr,
                "bass_env_u8": _encode_env_u8(bass_env),
                "role_sr": role_sr,
                "role_timeline": role_timeline,
                "roll_zones": roll_zones,
                "notes": [asdict(n) for n in notes],
            }
            cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    return BeatChart(
        bpm=bpm,
        duration=duration,
        notes=notes,
        bass_env=bass_env,
        env_sr=bass_sr,
        role_timeline=role_timeline,
        role_sr=role_sr,
        roll_zones=roll_zones,
        source=chart_source,
    )