"""
rza_sounds.py — Банк реальных «всратых» сэмплов RZA (Guitar Center) по ролям инструмента
и процедурный синтезаторный фолбэк + движок порчи бита в реальном времени.

Все сэмплы классифицированы по ролям: kick / snare / cowbell / hat / synth,
чтобы при промахе вместо бочки звучала всратая бочка RZA, а на месте каубела — каубелл RZA.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
from scipy.signal import butter, lfilter, resample_poly

try:
    import soundfile as _sf
except Exception:
    _sf = None



def _fade(sig: np.ndarray, sr: int, attack_ms: float = 4.0, release_ms: float = 20.0) -> np.ndarray:
    """Мягкие огибающие входа/выхода, чтобы не было щелчков."""
    n = len(sig)
    if n == 0:
        return sig
    att = min(n // 4, max(1, int(sr * attack_ms / 1000.0)))
    rel = min(n // 2, max(1, int(sr * release_ms / 1000.0)))
    out = sig.astype(np.float32, copy=True)
    out[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    out[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return out


def _bandpass(sig: np.ndarray, sr: int, low: float, high: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    lo = max(20.0, low) / nyq
    hi = min(nyq * 0.92, high) / nyq
    if lo >= hi:
        return sig
    b, a = butter(order, [lo, hi], btype="band")
    return lfilter(b, a, sig).astype(np.float32)


def _lowpass(sig: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    wn = min(0.92, max(20.0, cutoff) / nyq)
    b, a = butter(order, wn, btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def _highpass(sig: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    nyq = sr * 0.5
    wn = min(0.92, max(20.0, cutoff) / nyq)
    b, a = butter(order, wn, btype="high")
    return lfilter(b, a, sig).astype(np.float32)


def _normalize(sig: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    pk = float(np.max(np.abs(sig))) if len(sig) else 0.0
    if pk < 1e-6:
        return sig.astype(np.float32)
    return (sig / pk * target_peak).astype(np.float32)


def _to_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Преобразует моно в стерео с лёгким панорамированием (-1..1)."""
    pan = max(-0.7, min(0.7, pan))
    l_gain = np.sqrt(0.5 * (1.0 - pan))
    r_gain = np.sqrt(0.5 * (1.0 + pan))
    return np.stack([mono * l_gain, mono * r_gain], axis=1).astype(np.float32)


def _saw(phase: np.ndarray) -> np.ndarray:
    return 2.0 * (phase / (2.0 * np.pi) % 1.0) - 1.0


def _square(phase: np.ndarray) -> np.ndarray:
    return np.where(np.sin(phase) >= 0.0, 1.0, -1.0).astype(np.float32)


def _synth_rza_dinky_riff(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Дешёвый пластиковый ASR-X/Casio синт, играющий кривую фальшивую мелодию."""
    # Нарочито фальшивые интервалы (тритон + малая секунда)
    notes_hz = rng.choice(
        [
            [311.13, 329.63, 220.0],
            [440.0, 466.16, 311.13],
            [370.0, 523.25, 349.23],
            [277.18, 392.0, 261.63],
        ]
    )
    parts = []
    for i, f in enumerate(notes_hz):
        dur = 0.10 if i < 2 else 0.18
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        # Кривой питч-бенд и дешёвое вибрато
        detune = 1.0 + 0.025 * np.sin(2.0 * np.pi * 11.0 * t) - 0.04 * (t / dur)
        phase = 2.0 * np.pi * np.cumsum(f * detune) / sr
        raw = 0.65 * _saw(phase) + 0.35 * _square(phase * 1.007)
        env = np.exp(-t * (12.0 if i < 2 else 7.5))
        tone = _bandpass(raw * env, sr, 420.0, 2800.0, order=2)
        parts.append(_fade(tone, sr, 3.0, 15.0))
    return _normalize(np.concatenate(parts), 0.82)


def _synth_rza_clash_chord(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Диссонансный пластиковый аккорд «куда нажал RZA?!»."""
    dur = 0.42
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    base = float(rng.choice([261.63, 293.66, 329.63]))
    # Кластер из полутонов и тритона
    ratios = [1.0, 1.0595, 1.4142, 1.94]
    sig = np.zeros(n, dtype=np.float32)
    for r in ratios:
        f = base * r * (1.0 + 0.015 * np.sin(2.0 * np.pi * 7.5 * t))
        phase = 2.0 * np.pi * np.cumsum(f) / sr
        sig += 0.5 * _saw(phase) + 0.5 * np.sin(phase * 2.0)
    env = np.exp(-t * 5.2)
    sig = _bandpass(sig * env, sr, 300.0, 3200.0, order=2)
    return _normalize(_fade(sig, sr, 4.0, 35.0), 0.82)


def _synth_wet_fart_808(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Всратый пердящий 808 бас со срывом питча и треском."""
    dur = 0.44
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    f_start = float(rng.uniform(135.0, 175.0))
    f_end = float(rng.uniform(34.0, 48.0))
    freq = f_end + (f_start - f_end) * np.exp(-t * 14.0)
    # Треск/пузырение диафрагмы ~24-32 Гц
    flutter = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(22.0, 33.0) * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    sub = np.sin(phase) + 0.55 * _saw(phase)
    noise = rng.normal(0.0, 0.28, n).astype(np.float32)
    noise = _bandpass(noise, sr, 140.0, 620.0, order=2)
    raw = np.tanh((sub * flutter + noise * np.exp(-t * 4.5)) * 2.8)
    env = np.exp(-t * 4.0)
    return _normalize(_fade(raw * env, sr, 5.0, 40.0), 0.90)


def _synth_rusty_cowbell(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Ржавый 808 cowbell мимо ноты (кривые металлические гармоники)."""
    dur = 0.28
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    f0 = float(rng.uniform(490.0, 630.0))
    s1 = _square(2.0 * np.pi * f0 * t)
    s2 = _square(2.0 * np.pi * (f0 * 1.473) * t)
    s3 = np.sin(2.0 * np.pi * (f0 * 2.13) * t)
    raw = 0.45 * s1 + 0.40 * s2 + 0.35 * (s1 * s2) + 0.25 * s3
    env = 0.6 * np.exp(-t * 28.0) + 0.4 * np.exp(-t * 9.5)
    sig = _bandpass(raw * env, sr, 550.0, 3400.0, order=2)
    return _normalize(_fade(sig, sr, 1.5, 25.0), 0.85)


def _synth_broken_flute(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Сорванная блокфлейта с петухом и сипением."""
    dur = 0.36
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    f0 = float(rng.uniform(620.0, 780.0))
    crack = np.where(t > dur * 0.38, 1.49, 1.0)
    freq = f0 * crack * (1.0 + 0.04 * np.sin(2.0 * np.pi * 16.0 * t))
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    flute = 0.7 * np.sin(phase) + 0.3 * np.sin(2.0 * phase) + 0.18 * _saw(phase)
    breath = _bandpass(rng.normal(0.0, 0.25, n).astype(np.float32), sr, 1200.0, 4800.0)
    env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.4
    return _normalize(_fade((flute + breath) * env, sr, 8.0, 25.0), 0.80)


def _synth_clown_honk(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Противный двойной гудок / клаксон клоуна."""
    parts = []
    for k, (f0, f1, dur) in enumerate([(395.0, 355.0, 0.10), (310.0, 235.0, 0.19)]):
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        freq = np.linspace(f0, f1, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        raw = 0.7 * _saw(phase) + 0.3 * _square(phase)
        nasal = _bandpass(raw, sr, 500.0, 2100.0, order=2)
        parts.append(_fade(nasal, sr, 4.0, 15.0))
        if k == 0:
            parts.append(np.zeros(int(sr * 0.03), dtype=np.float32))
    return _normalize(np.concatenate(parts), 0.82)


def _synth_duck_quack(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Утиный кряк / скрипучий сэмпл."""
    dur = 0.24
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    freq = 430.0 - 165.0 * (t / dur) + 25.0 * np.sin(2.0 * np.pi * 24.0 * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    raw = _saw(phase) + 0.5 * _saw(phase * 1.5)
    # Формантный срез
    q1 = _bandpass(raw, sr, 850.0, 1650.0, order=3)
    env = np.sin(np.pi * t / dur) ** 0.55
    return _normalize(_fade(q1 * env, sr, 5.0, 20.0), 0.84)


def _synth_boing_spring(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Мультяшный пружинный «БДЫНЬ-ОИНГ»."""
    dur = 0.38
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    sweep = 120.0 + 360.0 * (1.0 - np.exp(-t * 15.0)) * np.exp(-t * 2.0)
    wobble = sweep * (1.0 + 0.26 * np.sin(2.0 * np.pi * 19.0 * t))
    phase = 2.0 * np.pi * np.cumsum(wobble) / sr
    raw = np.sin(phase) + 0.35 * np.sin(2.0 * phase)
    env = np.exp(-t * 4.5)
    return _normalize(_fade(raw * env, sr, 3.0, 30.0), 0.86)


def _synth_vinyl_rip(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Жёсткий срыв иглы по пластинке + треск."""
    dur = 0.30
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    f = 1900.0 * np.exp(-t * 11.0) + 110.0
    phase = 2.0 * np.pi * np.cumsum(f) / sr
    chirp = _saw(phase) * np.exp(-t * 8.0)
    scratch_noise = _bandpass(rng.normal(0.0, 0.5, n).astype(np.float32), sr, 900.0, 5500.0)
    scratch_mod = scratch_noise * (0.5 + 0.5 * np.sin(2.0 * np.pi * 28.0 * t))
    thump = np.sin(2.0 * np.pi * 85.0 * t) * np.exp(-t * 18.0)
    return _normalize(_fade(chirp * 0.6 + scratch_mod * 0.7 + thump * 0.8, sr, 2.0, 20.0), 0.86)


def _synth_plastic_bonk(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Двойной пустой пластиковый стук / кривой римшот."""
    parts = []
    for k, delay in enumerate([0.0, 0.085]):
        dur = 0.12
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        f0 = 290.0 if k == 0 else 235.0
        f = f0 * (0.55 + 0.45 * np.exp(-t * 30.0))
        phase = 2.0 * np.pi * np.cumsum(f) / sr
        sig = (np.sin(phase) + 0.3 * _square(phase * 1.41)) * np.exp(-t * 24.0)
        parts.append((int(delay * sr), _fade(sig, sr, 1.5, 15.0)))
    total_n = int(sr * 0.25)
    out = np.zeros(total_n, dtype=np.float32)
    for start, p in parts:
        end = min(total_n, start + len(p))
        out[start:end] += p[: end - start]
    return _normalize(out, 0.86)


def _synth_sad_brass(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Короткий всратый «уа-уааа» фейл-брасс на потерю комбо."""
    notes = [(293.66, 0.14), (277.18, 0.14), (246.94, 0.32)]
    parts = []
    for i, (f, dur) in enumerate(notes):
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
        slide = f * (1.0 - 0.18 * (t / dur) ** 2) if i == 2 else f
        vib = slide * (1.0 + 0.02 * np.sin(2.0 * np.pi * 8.0 * t))
        phase = 2.0 * np.pi * np.cumsum(vib) / sr
        raw = 0.7 * _saw(phase) + 0.3 * _square(phase * 0.5)
        brass = _lowpass(raw, sr, 1450.0)
        parts.append(_fade(brass * np.exp(-t * 2.5), sr, 6.0, 20.0))
    return _normalize(np.concatenate(parts), 0.84)


def _synth_new_year_hit_sparkle(sr: int) -> np.ndarray:
    """Лёгкий чистый новогодний перезвон (тихий, не перебивает трек) на большое комбо."""
    dur = 0.22
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    sig = (
        0.5 * np.sin(2.0 * np.pi * 1567.98 * t)
        + 0.4 * np.sin(2.0 * np.pi * 2093.00 * t)
        + 0.3 * np.sin(2.0 * np.pi * 2637.02 * t)
    ) * np.exp(-t * 14.0)
    return _normalize(_fade(sig, sr, 2.0, 30.0), 0.45)


@dataclass
class ActiveVoice:
    buf: np.ndarray
    pos: int = 0
    gain: float = 1.0


RZA_ROLES: tuple[str, ...] = ("kick", "snare", "cowbell", "hat", "synth")

_ROLE_ALIASES: dict[str, str] = {
    "kick": "kick",
    "808": "kick",
    "sub": "kick",
    "bass": "kick",
    "snare": "snare",
    "clap": "snare",
    "rim": "snare",
    "cowbell": "cowbell",
    "perc": "cowbell",
    "woodblock": "cowbell",
    "bell": "cowbell",
    "hat": "hat",
    "hihat": "hat",
    "crash": "hat",
    "cymbal": "hat",
    "synth": "synth",
    "brass": "synth",
    "horn": "synth",
    "chord": "synth",
    "melody": "synth",
}


def normalize_rza_role(role: Optional[str]) -> str:
    """Приводит имя музыкальной роли к одной из 5 канонических ролей или 'auto'."""
    if not role:
        return "auto"
    return _ROLE_ALIASES.get(str(role).strip().lower(), "auto")


def _load_wav_stereo(path: Path, target_sr: int) -> Optional[np.ndarray]:
    """Читает WAV-сэмпл, при необходимости пересемплирует и приводит к (N, 2) float32."""
    try:
        if _sf is not None:
            data, sr = _sf.read(str(path), dtype="float32")
        else:
            from scipy.io import wavfile
            sr, raw = wavfile.read(str(path))
            if raw.dtype.kind in ("i", "u"):
                info = np.iinfo(raw.dtype)
                scale = float(max(abs(info.min), info.max))
                data = raw.astype(np.float32) / max(1.0, scale)
            else:
                data = raw.astype(np.float32)
    except Exception:
        return None

    if data.size == 0 or sr <= 0:
        return None
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    data = data.astype(np.float32, copy=False)

    if int(sr) != int(target_sr):
        g = math.gcd(int(target_sr), int(sr))
        up = int(target_sr) // g
        down = int(sr) // g
        data = resample_poly(data, up, down, axis=0).astype(np.float32)

    return np.ascontiguousarray(data, dtype=np.float32)


class RzaSoundBank:
    """
    Банк «всратых» звуков (реальные сэмплы RZA + процедурный фолбэк) и полифонический микшер.
    Поддерживает классификацию по музыкальным ролям: kick / snare / cowbell / hat / synth.
    """

    def __init__(self, sr: int = 44100, seed: int = 2026, samples_dir: Optional[Path] = None):
        self.sr = sr
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._voices: list[ActiveVoice] = []
        self._samples_dir: Optional[Path] = (
            Path(__file__).resolve().parent / "rza_samples" if samples_dir is None else samples_dir
        )
        self._cursed_pool: list[tuple[str, np.ndarray]] = []
        self._heavy_fail_pool: list[tuple[str, np.ndarray]] = []
        self._role_pools: dict[str, list[tuple[str, np.ndarray]]] = {r: [] for r in RZA_ROLES}
        self._last_picked: dict[str, int] = {}
        self.using_real_samples: bool = False
        self._combo_sparkle: np.ndarray = np.zeros((1, 2), dtype=np.float32)
        self._build_bank()

    def set_sample_rate(self, sr: int) -> None:
        if sr != self.sr and sr > 0:
            self.sr = sr
            self._build_bank()

    def reload(self) -> None:
        """Перечитывает manifest.json и обновляет активные сэмплы."""
        self._build_bank()

    def load_catalog(self) -> list[dict]:
        """Возвращает полный список сэмплов из rza_samples/ (включая выключенные)."""
        sdir = self._samples_dir
        if not sdir or not sdir.is_dir():
            return []
        entries: list[dict] = []
        seen: set[str] = set()
        manifest_path = sdir / "manifest.json"
        if manifest_path.exists():
            try:
                raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for e in raw:
                        if not isinstance(e, dict) or not e.get("file"):
                            continue
                        fn = str(e["file"])
                        if not (sdir / fn).exists():
                            continue
                        role = normalize_rza_role(e.get("role"))
                        if role == "auto":
                            role = normalize_rza_role(fn.split("_", 1)[0])
                        if role == "auto":
                            role = "synth"
                        entries.append({
                            "file": fn,
                            "role": role,
                            "label": str(e.get("label") or Path(fn).stem),
                            "dur": float(e.get("dur") or 0.35),
                            "group": str(e.get("group") or ("2:20" if "_220_" in fn else "early")),
                            "enabled": bool(e.get("enabled", True)),
                            "heavy": bool(e.get("heavy", role == "synth")),
                        })
                        seen.add(fn)
            except Exception:
                entries = []

        for wav_path in sorted(sdir.glob("*.wav")):
            if wav_path.name in seen:
                continue
            prefix = wav_path.stem.split("_", 1)[0]
            role = normalize_rza_role(prefix)
            if role == "auto":
                role = "synth"
            entries.append({
                "file": wav_path.name,
                "role": role,
                "label": f"Свой WAV: {wav_path.stem}",
                "dur": 0.4,
                "group": "custom",
                "enabled": True,
                "heavy": role == "synth",
            })
        return entries

    def save_catalog(self, entries: list[dict]) -> None:
        """Сохраняет manifest.json с выбранными галочками/ролями и перезагружает банк."""
        sdir = self._samples_dir
        if not sdir:
            return
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "manifest.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        self._build_bank()

    def load_sample_buf(self, filename: str) -> Optional[np.ndarray]:
        """Загружает конкретный WAV из каталога для прослушивания в UI."""
        sdir = self._samples_dir
        if not sdir or not filename:
            return None
        p = sdir / filename
        return _load_wav_stereo(p, self.sr) if p.exists() else None

    def _load_real_role_samples(
        self,
    ) -> tuple[dict[str, list[tuple[str, np.ndarray]]], list[tuple[str, np.ndarray]]]:
        role_map: dict[str, list[tuple[str, np.ndarray]]] = {r: [] for r in RZA_ROLES}
        heavy_list: list[tuple[str, np.ndarray]] = []
        sdir = self._samples_dir
        if not sdir or not sdir.is_dir():
            return role_map, heavy_list

        for entry in self.load_catalog():
            if not entry.get("enabled", True):
                continue
            wav_path = sdir / entry["file"]
            buf = _load_wav_stereo(wav_path, self.sr)
            if buf is None:
                continue
            role = entry["role"]
            label = entry["label"]
            role_map[role].append((label, buf))
            if entry.get("heavy") or role == "synth":
                heavy_list.append((label, buf))

        return role_map, heavy_list

    def _build_bank(self) -> None:
        sr = self.sr
        rng = self._rng

        # 1. Загружаем включённые реальные сэмплы RZA
        real_roles, real_heavy = self._load_real_role_samples()

        # 2. Процедурный синтез по тем же 5 ролям — оффлайн-фолбэк (если ни один WAV не включён)
        proc_makers: list[tuple[str, str, object]] = [
            ("cowbell", "Ржавый Cowbell", _synth_rusty_cowbell),
            ("cowbell", "Пустой Бонк", _synth_plastic_bonk),
            ("cowbell", "Пружина БДЫНЬ", _synth_boing_spring),
            ("kick", "Всратый 808", _synth_wet_fart_808),
            ("snare", "Срыв Иглы", _synth_vinyl_rip),
            ("hat", "Утка-Сэмпл", _synth_duck_quack),
            ("synth", "RZA Casio Synth", _synth_rza_dinky_riff),
            ("synth", "RZA Кластер!", _synth_rza_clash_chord),
            ("synth", "Сорванная Флейта", _synth_broken_flute),
            ("synth", "Клоун-Клаксон", _synth_clown_honk),
        ]
        proc_roles: dict[str, list[tuple[str, np.ndarray]]] = {r: [] for r in RZA_ROLES}
        for role, label, fn in proc_makers:
            for _ in range(2):
                mono = fn(sr, rng)
                pan = float(rng.uniform(-0.30, 0.30))
                proc_roles[role].append((label, _to_stereo(mono, pan)))

        proc_heavy = [
            ("Грустный Брасс RZA", _to_stereo(_synth_sad_brass(sr, rng), 0.0)),
            ("RZA Кластер!", _to_stereo(_synth_rza_clash_chord(sr, rng), -0.15)),
            ("Всратый 808", _to_stereo(_synth_wet_fart_808(sr, rng), 0.1)),
        ]

        real_all: list[tuple[str, np.ndarray]] = []
        for r in RZA_ROLES:
            real_all.extend(real_roles[r])
        real_count = len(real_all)

        role_pools: dict[str, list[tuple[str, np.ndarray]]] = {}
        all_pool: list[tuple[str, np.ndarray]] = []
        if real_count > 0:
            # Если пользователь выбрал конкретные галочки — на недостающие роли берём только выбранные им WAV
            for r in RZA_ROLES:
                role_pools[r] = list(real_roles[r]) if real_roles[r] else list(real_all)
            all_pool = list(real_all)
            heavy = list(real_heavy) if real_heavy else list(real_all)
        else:
            for r in RZA_ROLES:
                role_pools[r] = list(proc_roles[r])
                all_pool.extend(proc_roles[r])
            heavy = list(proc_heavy)

        sparkle = _to_stereo(_synth_new_year_hit_sparkle(sr), 0.0)

        with self._lock:
            self.using_real_samples = real_count > 0
            self._role_pools = role_pools
            self._cursed_pool = all_pool
            self._heavy_fail_pool = heavy
            self._last_picked.clear()
            self._combo_sparkle = sparkle
            self._voices.clear()

    def available_roles(self) -> dict[str, int]:
        """Возвращает число доступных сэмплов для каждой музыкальной роли."""
        with self._lock:
            return {r: len(self._role_pools.get(r, [])) for r in RZA_ROLES}

    def trigger_cursed(self, gain: float = 0.95, heavy: bool = False, role: str = "auto") -> str:
        """
        Запускает всратый звук (с приоритетом по музыкальной роли kick/snare/cowbell/hat/synth)
        и возвращает его читаемую метку.
        """
        norm_role = normalize_rza_role(role)
        with self._lock:
            key = norm_role
            if norm_role != "auto" and self._role_pools.get(norm_role):
                src = self._role_pools[norm_role]
                # На жёсткой серии промахов (heavy) при роли synth — берём самые длинные хаос-барры
                if heavy and norm_role == "synth" and self._heavy_fail_pool:
                    src = self._heavy_fail_pool
                    key = "heavy"
            elif heavy and self._heavy_fail_pool:
                src = self._heavy_fail_pool
                key = "heavy"
            else:
                src = self._cursed_pool
                key = "auto"

            if not src:
                return "Всратый звук"

            n_src = len(src)
            idx = int(self._rng.integers(0, n_src))
            if n_src > 1 and idx == self._last_picked.get(key):
                idx = (idx + int(self._rng.integers(1, n_src))) % n_src
            self._last_picked[key] = idx

            label, buf = src[idx]
            # Монофония (choke) для промахов: новый RZA не наслаивается на старый в кашу (искры комбо не трогаем)
            self._voices = [v for v in self._voices if v.buf is self._combo_sparkle]
            eff_gain = float(gain) * (1.08 if (heavy and norm_role != "auto") else 1.0)
            self._voices.append(ActiveVoice(buf=buf, pos=0, gain=eff_gain))
            return label

    def trigger_sparkle(self, gain: float = 0.35) -> None:
        with self._lock:
            if len(self._voices) < 8:
                self._voices.append(ActiveVoice(buf=self._combo_sparkle, pos=0, gain=float(gain)))

    def clear(self) -> None:
        with self._lock:
            self._voices.clear()

    def mix_into(self, out: np.ndarray, master_sfx_vol: float = 1.0) -> None:
        """Добавляет активные всратые звуки в out shape=(frames, 2) прямо в audio callback."""
        frames = len(out)
        if frames == 0 or master_sfx_vol <= 0.0:
            return
        with self._lock:
            if not self._voices:
                return
            alive: list[ActiveVoice] = []
            for v in self._voices:
                rem = len(v.buf) - v.pos
                if rem <= 0:
                    continue
                n = min(frames, rem)
                out[:n] += v.buf[v.pos : v.pos + n] * (v.gain * master_sfx_vol)
                v.pos += n
                if v.pos < len(v.buf):
                    alive.append(v)
            self._voices = alive


def mangle_instrumental_chunk(
    chunk: np.ndarray,
    sabotage: float,
    phase_idx: int,
    sr: int,
) -> np.ndarray:
    """
    Быстро и в float32 делает мягкий lo-fi «эффект за стеной» при RZA-моменте:
    - лёгкий sample-and-hold (2..6 сэмплов)
    - ровный прижим громкости до -35% без ломающего ритм wobble и без 67 Гц сирены.
    """
    if sabotage <= 0.02 or len(chunk) == 0:
        return chunk

    s = float(min(1.0, max(0.0, sabotage)))
    n = len(chunk)
    out = np.array(chunk, dtype=np.float32, copy=True)

    # 1. Мягкий sample-and-hold (2..6 сэмплов вместо жёсткого 2..12)
    hold = int(2 + s * 4)
    if hold >= 2 and n >= hold:
        idx = (np.arange(n) // hold) * hold
        mix_crush = np.float32(min(0.55, 0.15 + 0.40 * s))
        out = out * (np.float32(1.0) - mix_crush) + out[idx] * mix_crush

    # 2. Ровный прижим громкости без синусоидального дрожания и без 67 Гц ринг-модуляции
    out *= np.float32(1.0 - 0.35 * s)
    return out
