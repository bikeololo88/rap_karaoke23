"""
newyear_stage.py — Новогодняя сцена дуэта: Караоке (Игрок 1) + GTA SA Lowrider Бит на Haute42 (Игрок 2).

Содержит:
- DuoAudioEngine: микс минуса + подсказки вокала + реальновременная «порча бита» + RzaSoundBank
- DuoStageWindow: полноэкранное окно с текстом караоке, падающим снегом, гирляндой,
  прыгающим новогодним лоурайдером в стиле GTA San Andreas и ритм-дорогой для Haute42
- DuoResultsDialog: праздничный экран итогов раунда и ранг дуэта
"""

from __future__ import annotations

import math
import os
import time
import threading
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

try:
    import sounddevice as sd
    AUDIO_OK = True
except Exception:
    sd = None
    AUDIO_OK = False

from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QRect, QRectF, QPointF
from PyQt6.QtGui import (
    QPainter, QColor, QFont, QPen, QBrush, QLinearGradient,
    QPainterPath, QFontMetrics, QKeyEvent, QPolygonF, QPixmap,
)
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QSlider, QDialog, QMessageBox, QFrame,
)

from beat_engine import (
    BeatChart, BeatNote, DIFFICULTIES, DifficultyConfig,
    LANE_ARROWS, LANE_COLORS_HEX, LANE_COLORS_RGB, LANES,
    build_beat_chart,
)
from haute42_driver import Haute42Controller
from rza_sounds import RzaSoundBank, mangle_instrumental_chunk
from street_brawler import StreetBrawler
from tekken_arena import TekkenArena
from vocal_scorer import MicEngine, RapScorer, has_working_mic


# ══════════════════════════════════════════════════════════════════════════════
#  ДУО АУДИО-ДВИЖОК (МИНУС + ВОКАЛ + RZA САБОТАЖ)
# ══════════════════════════════════════════════════════════════════════════════
class DuoAudioEngine:
    def __init__(self):
        self._inst: Optional[np.ndarray] = None
        self._voc: Optional[np.ndarray] = None
        self.sr = 44100
        self._pos = 0
        self._playing = False
        self._lock = threading.Lock()
        self.vol_inst = 1.0
        self.vol_voc = 0.15
        self.vol_sfx = 1.0
        self._sabotage = 0.0
        self._sabotage_hold = 0.0
        self._duck_only = 0.0
        self._last_rza_sfx_ts = -10.0
        self._last_heavy_ts = -10.0
        self._stream = None
        self.rza_bank = RzaSoundBank(sr=44100)
        self._last_cb_perf = 0.0
        self._cb_pos_samples = 0
        self._dac_delay = 0.048
        self.beat_offset_s: float = 0.0
        self.chord_boost: float = 1.0
        self._chord_boost_cur: float = 1.0
        self.current_rms: float = 0.0

    def load(self, voc_path: Path, inst_path: Path) -> None:
        v, sr = sf.read(str(voc_path), dtype="float32")
        i, _ = sf.read(str(inst_path), dtype="float32")
        self.sr = int(sr)
        self.rza_bank.set_sample_rate(self.sr)

        def stereo(a: np.ndarray) -> np.ndarray:
            return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]

        v, i = stereo(v), stereo(i)
        n = min(len(v), len(i))
        self._voc = v[:n].astype(np.float32)
        self._inst = i[:n].astype(np.float32)
        self._pos = 0
        self._cb_pos_samples = 0
        self._last_cb_perf = 0.0
        self._sabotage = 0.0
        self._sabotage_hold = 0.0
        self._duck_only = 0.0
        self._last_rza_sfx_ts = -10.0
        self._last_heavy_ts = -10.0

    def trigger_soft_duck(self, amount: float = 0.22) -> None:
        """Мягкий провал громкости на ~120 мс (как в Guitar Hero) без RZA и грязи."""
        with self._lock:
            self._duck_only = max(self._duck_only, float(amount))

    def trigger_miss(
        self,
        tier: int = 1,          # 0 = только duck, 1 = тихий RZA без саботажа, 2 = полный RZA-момент
        role: str = "auto",
        rza_cooldown_s: float = 3.5,
        heavy_cooldown_s: float = 7.5,
    ) -> str:
        now = time.perf_counter()
        if tier <= 0:
            self.trigger_soft_duck(0.22)
            return ""

        # Кулдаун на обычный RZA-звук -> если слишком рано, делаем только мягкий duck
        if (now - self._last_rza_sfx_ts) < rza_cooldown_s:
            self.trigger_soft_duck(0.18)
            return ""

        is_heavy = (tier >= 2) and ((now - self._last_heavy_ts) >= heavy_cooldown_s)
        gain = 0.72 if is_heavy else 0.48
        label = self.rza_bank.trigger_cursed(gain=gain, heavy=is_heavy, role=role)
        self._last_rza_sfx_ts = now

        with self._lock:
            if is_heavy:
                self._last_heavy_ts = now
                self._sabotage = 0.55        # мягкий саботаж вместо 1.0
                self._sabotage_hold = 0.18   # коротко, чтобы рэпер не сбился
            else:
                self._duck_only = max(self._duck_only, 0.25)
        return label

    def reset_miss_state(self) -> None:
        with self._lock:
            self._sabotage = 0.0
            self._sabotage_hold = 0.0
            self._duck_only = 0.0
            self._last_rza_sfx_ts = -10.0
            self._last_heavy_ts = -10.0

    def trigger_hit(self, combo: int = 1) -> None:
        with self._lock:
            self._sabotage = 0.0
            self._sabotage_hold = 0.0
        if combo > 0 and combo % 10 == 0:
            self.rza_bank.trigger_sparkle(gain=0.32)

    def _cb(self, outdata, frames, time_info, status):
        with self._lock:
            outdata.fill(0)
            now_perf = time.perf_counter()
            if not self._playing or self._inst is None:
                self._last_cb_perf = 0.0
                return

            remaining = len(self._inst) - self._pos
            if remaining <= 0:
                self._playing = False
                self._last_cb_perf = 0.0
                return

            try:
                if time_info and time_info.outputBufferDacTime > 0 and time_info.currentTime > 0:
                    d = float(time_info.outputBufferDacTime - time_info.currentTime)
                    if 0.005 <= d <= 0.30:
                        self._dac_delay = 0.7 * self._dac_delay + 0.3 * d
            except Exception:
                pass

            self._cb_pos_samples = self._pos
            self._last_cb_perf = now_perf

            chunk_size = min(frames, remaining)
            # Плавный +1 дБ драйв-буст минуса во время удержания 3–4-кнопочного супер-аккорда
            if abs(self.chord_boost - self._chord_boost_cur) > 0.001 or abs(self._chord_boost_cur - 1.0) > 0.001:
                self._chord_boost_cur += (self.chord_boost - self._chord_boost_cur) * 0.25
                inst_gain = self.vol_inst * self._chord_boost_cur
            else:
                inst_gain = self.vol_inst
            inst_chunk = self._inst[self._pos : self._pos + chunk_size] * inst_gain
            voc_chunk = self._voc[self._pos : self._pos + chunk_size] * self.vol_voc

            if self._duck_only > 0.005:
                inst_chunk = inst_chunk * np.float32(1.0 - self._duck_only)
                self._duck_only = max(0.0, self._duck_only - (chunk_size / max(1, self.sr)) * 2.2)

            if self._sabotage > 0.02 and self.vol_sfx > 0.05:
                inst_chunk = mangle_instrumental_chunk(
                    inst_chunk,
                    self._sabotage * min(1.0, self.vol_sfx),
                    self._pos,
                    self.sr,
                )
                dt = chunk_size / max(1, self.sr)
                if self._sabotage_hold > 0.0:
                    self._sabotage_hold = max(0.0, self._sabotage_hold - dt)
                else:
                    self._sabotage = max(0.0, self._sabotage - dt * 2.1)

            mixed = inst_chunk + voc_chunk
            self.rza_bank.mix_into(mixed, master_sfx_vol=self.vol_sfx)
            if chunk_size > 0:
                # Быстрая оценка RMS (без лишней квадратичной копии) для bleed-гейта микрофона
                self.current_rms = float(np.mean(np.abs(mixed))) * 1.25
            np.clip(mixed, -1.0, 1.0, out=mixed)
            outdata[:chunk_size] = mixed
            self._pos += chunk_size

    def play(self) -> None:
        if not AUDIO_OK or sd is None or self._inst is None:
            return
        try:
            sd.stop()
        except Exception:
            pass
        if self._stream:
            try:
                self._stream.close()
            except Exception:
                pass
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            channels=2,
            callback=self._cb,
            dtype="float32",
            blocksize=1024,
            latency=0.04,
        )
        try:
            lat = float(self._stream.latency)
            if 0.005 <= lat <= 0.30:
                self._dac_delay = lat
        except Exception:
            pass
        self._playing = True
        self._stream.start()

    def pause(self) -> None:
        with self._lock:
            self._playing = not self._playing

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._pos = 0
            self._cb_pos_samples = 0
            self._last_cb_perf = 0.0
            self._sabotage = 0.0
            self._sabotage_hold = 0.0
            self._duck_only = 0.0
            self.current_rms = 0.0
        self.rza_bank.clear()
        if self._stream:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def seek(self, sec: float) -> None:
        with self._lock:
            self._pos = max(0, int(sec * self.sr))
            self._cb_pos_samples = self._pos
            self._last_cb_perf = 0.0

    @property
    def sabotage_level(self) -> float:
        return self._sabotage

    @property
    def position(self) -> float:
        base_s = self._cb_pos_samples / max(1, self.sr)
        if self._playing and self._last_cb_perf > 0.0:
            dt = max(0.0, min(0.075, time.perf_counter() - self._last_cb_perf))
        else:
            dt = 0.0
        return max(0.0, base_s + dt - self._dac_delay + self.beat_offset_s)

    @property
    def duration(self) -> float:
        return (len(self._inst) / self.sr) if self._inst is not None else 0.0

    @property
    def is_playing(self) -> bool:
        return self._playing


# ══════════════════════════════════════════════════════════════════════════════
#  ВИЗУАЛЬНЫЕ ЭФФЕКТЫ: СНЕГ И ВСПЛЫВАЮЩИЕ ПОДПИСИ
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Snowflake:
    x: float
    y: float
    r: float
    vy: float
    vx: float
    alpha: int
    phase: float


@dataclass
class HitPopup:
    text: str
    color: QColor
    created_at: float
    x_offset: float = 0.0
    y_shift: float = 0.0


@dataclass
class SmokePuff:
    x: float
    y: float
    vx: float
    vy: float
    r: float
    alpha: float
    color: QColor


# ══════════════════════════════════════════════════════════════════════════════
#  ИТОГОВЫЙ ДИАЛОГ ДУЭТА
# ══════════════════════════════════════════════════════════════════════════════
def compute_duo_verdict(team_score: int, p1_score: float, p2_acc: float, rza_fails: int) -> tuple[str, str]:
    if rza_fails >= 18 and p2_acc < 55:
        return "★ RZA ЛИЧНО ПОЗВОНИЛ И ОДОБРИЛ!", "Оливье вылетело из салатницы, но зато смешно!"
    if team_score >= 12000 and p2_acc >= 85:
        return "★ КОРОЛИ НОВОГОДНЕЙ ВЕЧЕРИНКИ! ★", "Чистейший флоу + гидравлика GTA без единого сбоя!"
    if p2_acc >= 75 and p1_score >= 55:
        return "❄ ЗОЛОТОЙ ДУЭТ ПОД ЁЛКОЙ! ❄", "Санта в лоурайдере уже выехал за вами с шампанским!"
    if p2_acc >= 60:
        return "✦ БОДРЫЙ НОВОГОДНИЙ КАЧ!", "Пару раз зацепили бордюр, но бит удержали достойно!"
    if rza_fails >= 8:
        return "✖ СЛОМАЛИ БИТ, НО НЕ ДУХ!", "Всратые звуки сегодня победили, срочно реванш!"
    return "❄ РАЗМИНКА ПЕРЕД КУРАНТАМИ!", "Отличная попытка — самое время налить ещё и повторить!"


class DuoResultsDialog(QDialog):
    """Праздничный экран результатов для двоих игроков."""

    def __init__(self, summary: dict, parent=None):
        super().__init__(parent)
        self.summary = summary
        self.action = "menu"  # "menu" | "replay" | "next"
        self.setWindowTitle("★ Итоги новогоднего баттла")
        self.setMinimumSize(720, 490)
        self._build()

    def _build(self):
        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        lay.setContentsMargins(24, 20, 24, 20)

        rank_title, rank_sub = compute_duo_verdict(
            self.summary["team_score"],
            self.summary["p1_score"],
            self.summary["p2_accuracy"],
            self.summary["rza_fails"],
        )

        hdr = QLabel(rank_title)
        hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr.setStyleSheet("font-size: 22px; font-weight: bold; color: #ffd93d;")
        lay.addWidget(hdr)

        sub = QLabel(rank_sub)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size: 13px; color: #a8b5e0;")
        lay.addWidget(sub)

        track_lbl = QLabel(f"♪ {self.summary['track_name']}  •  {self.summary['difficulty_label']}")
        track_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        track_lbl.setStyleSheet("font-size: 13px; color: #4ce8ff; padding: 4px;")
        lay.addWidget(track_lbl)

        # Карточка командного скора
        team_box = QFrame()
        team_box.setStyleSheet(
            "QFrame { background: #161b33; border: 2px solid #ffd93d; border-radius: 12px; padding: 12px; }"
        )
        tb_lay = QVBoxLayout(team_box)
        team_title = QLabel(f"★ КОМАНДНЫЙ СКОР: {self.summary['team_score']:,} PTS")
        team_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        team_title.setStyleSheet("font-size: 26px; font-weight: bold; color: #ffd93d; border: none;")
        tb_lay.addWidget(team_title)
        if self.summary.get("synergy_bonus", 0) > 0:
            syn = QLabel(f"✦ Новогодняя синергия дуэта: +{self.summary['synergy_bonus']} pts")
            syn.setAlignment(Qt.AlignmentFlag.AlignCenter)
            syn.setStyleSheet("font-size: 12px; color: #2df08a; border: none;")
            tb_lay.addWidget(syn)
        lay.addWidget(team_box)

        # Две карточки игроков
        cards = QHBoxLayout()
        cards.setSpacing(12)

        c1 = QFrame()
        c1.setStyleSheet("QFrame { background: #12172b; border: 1px solid #35406e; border-radius: 10px; padding: 10px; }")
        l1 = QVBoxLayout(c1)
        p1_h = QLabel(f"♪ {self.summary['p1_name']}")
        p1_h.setStyleSheet("font-size: 16px; font-weight: bold; color: #4ce8ff; border: none;")
        l1.addWidget(p1_h)
        wm = float(self.summary.get("p1_word_match", -1.0))
        wm_str = f"  |  Слова(ASR): {wm:.0f}%" if wm >= 0 else ""
        p1_od = int(self.summary.get("p1_od_bonus", 0))
        od_p1_str = f"  (★ OD +{p1_od:,})" if p1_od > 0 else ""
        p1_body = QLabel(
            f"Очки за рэп: +{self.summary['p1_points']:,} pts{od_p1_str}  (балл {self.summary['p1_score']:.1f}/100)\n"
            f"Флоу: {self.summary['p1_rhythm']:.0f}%  |  Актив: {self.summary['p1_coverage']:.0f}%{wm_str}\n"
            f"Микрофон: {'Silero VAD ON' if self.summary['mic_used'] else 'Был выкл.'}"
        )
        p1_body.setWordWrap(True)
        p1_body.setStyleSheet("font-size: 12px; color: #dce3ff; border: none;")
        l1.addWidget(p1_body)
        cards.addWidget(c1, stretch=1)

        c2 = QFrame()
        c2.setStyleSheet("QFrame { background: #12172b; border: 1px solid #35406e; border-radius: 10px; padding: 10px; }")
        l2 = QVBoxLayout(c2)
        p2_h = QLabel(f"♦ {self.summary['p2_name']}")
        p2_h.setStyleSheet("font-size: 16px; font-weight: bold; color: #2df08a; border: none;")
        l2.addWidget(p2_h)
        hold_pts = int(self.summary.get("hold_pts", 0))
        od_cnt = int(self.summary.get("od_activations", 0))
        extra_str = f"\nХолды: +{hold_pts:,} pts  |  Овердрайв: {od_cnt}×" if (hold_pts or od_cnt) else ""
        p2_body = QLabel(
            f"Скор бита: {self.summary['p2_score']:,} pts\n"
            f"Точность: {self.summary['p2_accuracy']:.1f}%  |  Макс комбо: x{self.summary['max_combo']}\n"
            f"Идеально: {self.summary['perfect']}  |  В бит: {self.summary['good']}  |  Мимо: {self.summary['miss']}\n"
            f"Всратых звуков RZA: {self.summary['rza_fails']}{extra_str}"
        )
        p2_body.setWordWrap(True)
        p2_body.setStyleSheet("font-size: 12px; color: #dce3ff; border: none;")
        l2.addWidget(p2_body)
        cards.addWidget(c2, stretch=1)
        lay.addLayout(cards)

        # Кнопки
        btn_row = QHBoxLayout()
        b_replay = QPushButton("↻ Переиграть")
        b_replay.clicked.connect(lambda: (setattr(self, "action", "replay"), self.accept()))
        tctx = self.summary.get("tower_context")
        if tctx:
            won = bool(self.summary.get("tower_victory", False))
            has_next_floor = int(tctx.get("floor", 1)) < int(tctx.get("total_floors", 1))
            b_next = QPushButton("▲ Следующий этаж башни" if (won and has_next_floor) else "▲ К Башням")
        else:
            b_next = QPushButton("▶▶ Следующий трек")
        b_next.clicked.connect(lambda: (setattr(self, "action", "next"), self.accept()))
        b_menu = QPushButton("≡ В меню и лидерборд")
        b_menu.clicked.connect(lambda: (setattr(self, "action", "menu"), self.accept()))
        btn_row.addWidget(b_replay)
        btn_row.addWidget(b_next)
        btn_row.addWidget(b_menu)
        lay.addLayout(btn_row)


# ══════════════════════════════════════════════════════════════════════════════
#  8-КЛИКОВАЯ АУДИО-КАЛИБРОВКА ЗАДЕРЖКИ (audio_offset_ms)
# ══════════════════════════════════════════════════════════════════════════════
class AudioOffsetCalibDialog(QDialog):
    """Играет 8 кликов (100 BPM), считает медиану (click - tap) для колонок/Bluetooth."""

    NUM_CLICKS = 8
    PERIOD_S = 0.60

    def __init__(self, haute42: Optional[Haute42Controller] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Калибровка задержки бита")
        self.setFixedSize(460, 230)
        self.setStyleSheet(
            "QDialog { background: #0c1022; color: #eef2ff; }"
            "QPushButton { background: #17203d; color: #eef2ff; border: 1px solid #334273; border-radius: 7px; padding: 8px 16px; font-weight: bold; }"
            "QPushButton:hover { border-color: #ffd93d; color: #ffd93d; }"
        )
        self.haute42 = haute42
        self.result_offset_ms: Optional[int] = None
        self._sr = 44100
        self._stream = None
        self._t0_perf = 0.0
        self._pos = 0
        self._deltas: list[float] = []
        self._click_buf = self._build_click_track()

        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        title = QLabel("◎  Нажми 8 раз в такт кликам")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #ffd93d;")
        lay.addWidget(title)

        hint = QLabel("Любая кнопка Haute42 или Пробел / Q / W / E / R")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #9bb0e6; font-size: 12px;")
        lay.addWidget(hint)

        self.status_lbl = QLabel("Готово — 0 / 8")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_lbl.setStyleSheet("font-size: 18px; font-weight: bold; color: #4ce8ff;")
        lay.addWidget(self.status_lbl)

        btns = QHBoxLayout()
        self.start_btn = QPushButton("▶ Старт")
        self.start_btn.clicked.connect(self._start_clicks)
        btns.addWidget(self.start_btn)
        cancel_btn = QPushButton("Закрыть")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(cancel_btn)
        lay.addLayout(btns)

        self._poll = QTimer(self)
        self._poll.setInterval(8)
        self._poll.timeout.connect(self._tick)

    def _build_click_track(self) -> np.ndarray:
        total_s = (self.NUM_CLICKS + 1) * self.PERIOD_S
        buf = np.zeros(int(total_s * self._sr), dtype=np.float32)
        click_n = int(0.035 * self._sr)
        tt = np.arange(click_n, dtype=np.float32) / self._sr
        for i in range(self.NUM_CLICKS):
            freq = 1480.0 if (i % 4 == 0) else 980.0
            ping = 0.55 * np.sin(2.0 * np.pi * freq * tt) * np.exp(-tt * 95.0)
            s0 = int((0.40 + i * self.PERIOD_S) * self._sr)
            buf[s0 : s0 + click_n] += ping.astype(np.float32)
        return np.stack([buf, buf], axis=1)

    def _start_clicks(self) -> None:
        self._deltas.clear()
        self._pos = 0
        self._t0_perf = 0.0
        self.start_btn.setEnabled(False)
        self.status_lbl.setText("Слушай клики — 0 / 8")
        if self.haute42 and self.haute42.connected:
            while not self.haute42.events.empty():
                try:
                    self.haute42.events.get_nowait()
                except Exception:
                    break
        if AUDIO_OK and sd is not None:
            try:
                self._stop_stream()
                self._stream = sd.OutputStream(
                    samplerate=self._sr,
                    channels=2,
                    callback=self._cb,
                    dtype="float32",
                    blocksize=512,
                )
                self._stream.start()
            except Exception:
                self._t0_perf = time.perf_counter()
        else:
            self._t0_perf = time.perf_counter()
        self._poll.start()

    def _cb(self, outdata, frames, _time_info, _status):
        outdata.fill(0)
        if self._t0_perf == 0.0:
            self._t0_perf = time.perf_counter()
        rem = len(self._click_buf) - self._pos
        if rem <= 0:
            return
        n = min(frames, rem)
        outdata[:n] = self._click_buf[self._pos : self._pos + n]
        self._pos += n

    def _record_tap(self, ts: float) -> None:
        if self._t0_perf == 0.0:
            return
        t_rel = ts - self._t0_perf
        click_times = [0.40 + i * self.PERIOD_S for i in range(self.NUM_CLICKS)]
        nearest = min(click_times, key=lambda ct: abs(t_rel - ct))
        delta = t_rel - nearest  # >0 = нажал позже клика -> offset должен быть отрицательным
        if abs(delta) <= 0.25:
            self._deltas.append(delta)
            self.status_lbl.setText(f"Поймано {len(self._deltas)} / {self.NUM_CLICKS} ({-delta*1000:+.0f} мс)")
            if len(self._deltas) >= self.NUM_CLICKS:
                self._finish()

    def _tick(self) -> None:
        if self.haute42 and self.haute42.connected:
            while not self.haute42.events.empty():
                try:
                    ev = self.haute42.events.get_nowait()
                    is_down = ev[2] if len(ev) == 3 else True
                    if is_down:
                        self._record_tap(ev[1])
                except Exception:
                    break
        if self._t0_perf > 0.0 and (time.perf_counter() - self._t0_perf) > (self.NUM_CLICKS + 1) * self.PERIOD_S:
            self._finish()

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if not e.isAutoRepeat() and e.key() in (
            Qt.Key.Key_Space, Qt.Key.Key_Q, Qt.Key.Key_W, Qt.Key.Key_E, Qt.Key.Key_R,
            Qt.Key.Key_Left, Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_Right,
        ):
            self._record_tap(time.perf_counter())
            return
        super().keyPressEvent(e)

    def _finish(self) -> None:
        self._poll.stop()
        self._stop_stream()
        if len(self._deltas) >= 3:
            self.result_offset_ms = int(np.clip(round(-float(np.median(self._deltas)) * 1000.0), -150, 150))
            self.accept()
        else:
            self.status_lbl.setText(f"Мало нажатий ({len(self._deltas)}) — попробуй ещё")
            self.start_btn.setEnabled(True)

    def _stop_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def closeEvent(self, e) -> None:
        self._poll.stop()
        self._stop_stream()
        super().closeEvent(e)


# ══════════════════════════════════════════════════════════════════════════════
#  ГЛАВНОЕ ОКНО СЦЕНЫ (КАРАОКЕ + GTA LOWRIDER + RZA)
# ══════════════════════════════════════════════════════════════════════════════
class DuoStageWindow(QWidget):
    """
    Полноэкранная новогодняя сцена для двоих:
    - Сверху: гирлянда, карточки игроков, командный скор, статус чистого/всратого бита
    - Центр: караоке-текст с пословной закраской и осциллограммой
    - Низ: GTA San Andreas Lowrider-тачка в шапке Санты + ритм-дорога для Haute42
    """

    session_finished = pyqtSignal(dict)

    def __init__(
        self,
        data: dict,
        settings: dict,
        haute42: Optional[Haute42Controller] = None,
        duo_mode: bool = True,
        tower_context: Optional[dict] = None,
    ):
        super().__init__()
        self.data = data
        self.settings = settings
        self.haute42 = haute42
        self.duo_mode = duo_mode
        self.tower_context = dict(tower_context) if tower_context else None

        self.p1_name = (settings.get("player1_name") or settings.get("player_name") or "МС Саня").strip()
        self.p2_name = (settings.get("player2_name") or "Битмейкер").strip()
        self.diff_key = settings.get("beat_difficulty", "normal")
        self.diff: DifficultyConfig = DIFFICULTIES.get(self.diff_key, DIFFICULTIES["normal"])
        self._beat_density = float(settings.get("beat_density", 1.0))
        self._scroll_scale = float(settings.get("scroll_scale", 1.0))
        self._window_scale = float(settings.get("window_scale", 1.0))
        if self.tower_context:
            self.diff_key = str(self.tower_context.get("difficulty", self.diff_key))
            self.diff = DIFFICULTIES.get(self.diff_key, self.diff)
            self._beat_density = float(self.tower_context.get("density", self._beat_density))

        self.setWindowTitle(f"🎄 {data.get('artist', '')} — {data.get('title', '')} | Новогодний Дуэт")
        self.setMinimumSize(1024, 680)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self.words: list[dict] = data["words"]
        self.inst_path = Path(data["instrumental"])
        self.voc_path = Path(data["vocals"])
        self.wpl = int(settings.get("words_per_line", 6))
        self.lines = [self.words[i : i + self.wpl] for i in range(0, len(self.words), self.wpl)]

        self.audio = DuoAudioEngine()
        self.audio.beat_offset_s = float(settings.get("audio_offset_ms", 0)) / 1000.0
        self.mic = MicEngine()
        self.scorer = RapScorer(enable_asr=bool(settings.get("enable_asr", True)))
        self._mic_used = False

        cache_dir = Path.home() / ".cache" / "rap_karaoke"
        file_hash = data.get("file_hash", "")
        if AUDIO_OK:
            self.audio.load(self.voc_path, self.inst_path)
            if self.audio._voc is not None:
                self.scorer.load_vocal_array(
                    self.audio._voc, self.audio.sr, track_hash=file_hash, cache_dir=cache_dir
                )
        self.scorer.set_words(self.words, lang=str(settings.get("lang", "ru")))

        self.chart: BeatChart = build_beat_chart(
            self.inst_path,
            file_hash,
            self.diff_key,
            cache_dir=cache_dir,
            density=self._beat_density,
        )
        # Сбрасываем состояния нот на случай повторного использования
        for n in self.chart.notes:
            n.hit_state = "pending"
            n.hold_state = "none"

        if self.tower_context:
            self.brawler = TekkenArena(self.tower_context)
        else:
            self.brawler = StreetBrawler()
        self.brawler.build_level(self.chart.notes, self.chart.duration, self.diff_key)

        # Настройки геймплея Guitar Hero × Дуэт
        self._highway_mode = str(settings.get("highway_mode", "gh4"))  # "gh4" | "gta1"
        self._soft_spam = bool(settings.get("soft_spam", False))
        self._battle_sabotage = bool(settings.get("battle_sabotage", True))

        # Игровое состояние Игрока 2 и синергии дуэта
        self.p2_score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfect_cnt = 0
        self.good_cnt = 0
        self.miss_cnt = 0
        self.rza_fails = 0
        self.miss_streak = 0
        self.last_rza_label = ""
        self.last_rza_ts = 0.0
        self._note_cursor = 0
        self._lyric_cursor = 0

        # Зажатия (Hold/Sustain), Овердрайв (Star Power) и Ролл перед дропом
        self._active_holds: dict[int, BeatNote] = {}
        self._hold_tick_accum = 0.0
        self._hold_pts_total = 0
        self._last_hold_break_ts = 0.0
        self.hype = 0.0             # 0..100 шкала «НОВОГОДНИЙ КАЧ»
        self._overdrive_until = 0.0
        self._od_shield = 0
        self._od_activations = 0
        self._p1_od_bonus = 0
        self._p1_prev_pts = 0
        self._roll_bonus_given: set[int] = set()
        self._roll_hits = 0

        self._kb_pressed = [False, False, False, False]
        self._approach_prox = [0.0, 0.0, 0.0, 0.0]
        self._kb_events: deque[tuple[int, float, bool]] = deque()
        self._popups: list[HitPopup] = []
        self._p1_popups: list[HitPopup] = []
        self._smoke: list[SmokePuff] = []

        # Кэш шрифтов и метрик (нулевые аллокации QFont/QFontMetrics в paintEvent на 60 FPS)
        self._f_hud_sm = QFont("DejaVu Sans", 9)
        self._f_hud_smb = QFont("DejaVu Sans", 9, QFont.Weight.Bold)
        self._f_hud_md = QFont("DejaVu Sans", 10, QFont.Weight.Bold)
        self._f_hud_nm = QFont("DejaVu Sans", 11, QFont.Weight.Bold)
        self._f_hud_pt = QFont("DejaVu Sans", 16, QFont.Weight.Bold)
        self._f_hud_tm = QFont("DejaVu Sans", 19, QFont.Weight.Bold)
        self._f_lyric_main = QFont("DejaVu Sans", 28, QFont.Weight.Bold)
        self._f_lyric_sub = QFont("DejaVu Sans", 17, QFont.Weight.Bold)
        self._f_lyric_adlib = QFont("DejaVu Sans", 20, QFont.Weight.Normal)
        self._f_lyric_adlib_sub = QFont("DejaVu Sans", 12, QFont.Weight.Normal)
        self._fm_lyric_main = QFontMetrics(self._f_lyric_main)
        self._fm_lyric_sub = QFontMetrics(self._f_lyric_sub)
        self._fm_lyric_adlib = QFontMetrics(self._f_lyric_adlib)
        self._fm_lyric_adlib_sub = QFontMetrics(self._f_lyric_adlib_sub)
        self._f_lyric_main_v = QFont("DejaVu Sans", 21, QFont.Weight.Bold)
        self._f_lyric_sub_v = QFont("DejaVu Sans", 14, QFont.Weight.Bold)
        self._f_lyric_adlib_v = QFont("DejaVu Sans", 15, QFont.Weight.Normal)
        self._f_lyric_adlib_sub_v = QFont("DejaVu Sans", 11, QFont.Weight.Normal)
        self._fm_lyric_main_v = QFontMetrics(self._f_lyric_main_v)
        self._fm_lyric_sub_v = QFontMetrics(self._f_lyric_sub_v)
        self._fm_lyric_adlib_v = QFontMetrics(self._f_lyric_adlib_v)
        self._fm_lyric_adlib_sub_v = QFontMetrics(self._f_lyric_adlib_sub_v)
        self._f_arrow_lg = QFont("DejaVu Sans", 15, QFont.Weight.Bold)
        self._f_arrow_sm = QFont("DejaVu Sans", 11, QFont.Weight.Bold)
        self._f_popup = QFont("DejaVu Sans", 14, QFont.Weight.Bold)
        self._f_countdown = QFont("DejaVu Sans", 16, QFont.Weight.Bold)
        self._f_empty_lyric = QFont("DejaVu Sans", 22, QFont.Weight.Bold)

        # Анимация новогоднего лоурайдера (GTA SA)
        self._car_y = 0.0
        self._car_vy = 0.0
        self._car_x = 0.0
        self._car_vx = 0.0
        self._car_tilt = 0.0
        self._car_vtilt = 0.0
        self._car_shake = 0.0
        self._car_glow = 0.0

        # Снежинки (умеренное число для плавного рендера в OBS)
        rng = np.random.default_rng(2026)
        self._snow: list[Snowflake] = [
            Snowflake(
                x=float(rng.uniform(0, 1)),
                y=float(rng.uniform(0, 1)),
                r=float(rng.uniform(1.6, 3.8)),
                vy=float(rng.uniform(0.03, 0.10)),
                vx=float(rng.uniform(-0.014, 0.014)),
                alpha=int(rng.integers(75, 175)),
                phase=float(rng.uniform(0, 6.28)),
            )
            for _ in range(26)
        ]

        # Кэш фона (QPixmap) и ширин строк караоке — без CSS-пересчёта и QFontMetrics в каждом кадре
        self._bg_pixmap: Optional[QPixmap] = None
        self._bg_size: tuple[int, int] = (0, 0)
        self._garland_pts: list[QPointF] = []
        self._lyric_cache: dict[tuple[int, bool], tuple[int, list]] = {}
        self._prog_frac: float = 0.0

        # Караоке state
        self._mic_wave = np.zeros(180, dtype=np.float32)
        self._score_tick = 0
        self._paused = False
        self._stopped = False
        self._sync_offset = 0.0
        self._prev_li = -1
        self._trans_t = 0.0
        self._TRANS_DUR = 0.18
        self._show_wave = False
        self._show_snow = True
        self._fallback_proc = None
        self._fallback_start_time = 0.0
        self._fallback_dur = self.chart.duration or 180.0
        self._last_tick_perf = time.perf_counter()

        self._build_ui()
        self._timer = QTimer(self)
        self._timer.setInterval(20)  # 50 FPS: плавный скролл с низким CPU под OBS-запись
        self._timer.timeout.connect(self._tick)

    # ── UI панель снизу ───────────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        lay.addStretch(1)

        bar = QWidget()
        bar.setFixedHeight(84)
        bar.setObjectName("DuoControlsBar")
        bar.setStyleSheet(
            "#DuoControlsBar { background: rgba(8, 12, 26, 235); border-top: 1px solid #263156; color: #e8eeff; }"
            "QPushButton { background: #17203d; color: #e8eeff; border: 1px solid #334273; border-radius: 6px; padding: 6px 10px; font-weight: bold; }"
            "QPushButton:hover { border-color: #ffd93d; color: #ffd93d; }"
            "QPushButton:checked { background: #ffd93d; color: #0b0e1c; }"
            "QLabel { color: #c7d2f2; font-size: 11px; }"
            "QSlider::groove:horizontal { height: 4px; background: #263055; border-radius: 2px; }"
            "QSlider::handle:horizontal { width: 14px; height: 14px; background: #ffd93d; border-radius: 7px; margin: -5px 0; }"
            "QSlider::sub-page:horizontal { background: #ffd93d; border-radius: 2px; }"
        )
        hl = QHBoxLayout(bar)
        hl.setContentsMargins(14, 6, 14, 6)
        hl.setSpacing(10)

        self.play_btn = QPushButton("⏸ Пауза")
        self.play_btn.setFixedHeight(44)
        self.play_btn.clicked.connect(self._toggle_pause)
        hl.addWidget(self.play_btn)

        stop_btn = QPushButton("■ Финиш")
        stop_btn.setFixedHeight(44)
        stop_btn.clicked.connect(self._stop)
        hl.addWidget(stop_btn)

        def slider_col(title: str, lo: int, hi: int, val: int, cb, width: int = 105):
            vl = QVBoxLayout()
            vl.setSpacing(2)
            vl.addWidget(QLabel(title))
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(val)
            sl.setFixedWidth(width)
            sl.valueChanged.connect(cb)
            vl.addWidget(sl)
            hl.addLayout(vl)
            return sl

        self.sl_inst = slider_col("♪ Минус", 0, 100, 100, lambda v: setattr(self.audio, "vol_inst", v / 100.0), 82)
        self.sl_voc = slider_col("★ Вокал", 0, 100, 15, lambda v: setattr(self.audio, "vol_voc", v / 100.0), 78)
        self.sl_sfx = slider_col("✦ RZA", 0, 150, 105, lambda v: setattr(self.audio, "vol_sfx", v / 100.0), 78)
        self.sl_sync = slider_col("⏱ Текст ±с", -350, 350, 0, lambda v: setattr(self, "_sync_offset", v / 100.0), 86)
        self.sl_sync.setToolTip("Подстройка подсветки текста (±3.5с, клавиши [ и ])")
        init_boff = int(round(self.audio.beat_offset_s * 1000))
        self.sl_beat_off = slider_col("♪ Бит ±мс", -150, 150, init_boff, self._on_beat_offset_changed, 82)
        self.sl_beat_off.setToolTip("Компенсация задержки колонок/Bluetooth для ритм-игры (±150 мс)")

        self.cal_btn = QPushButton("◎")
        self.cal_btn.setFixedSize(36, 40)
        self.cal_btn.setToolTip("8-кликовая калибровка задержки бита (Haute42 или Пробел/Q/W/E/R)")
        self.cal_btn.clicked.connect(self._open_offset_calibrator)
        hl.addWidget(self.cal_btn)

        self.mode_btn = QPushButton("4Л ↕ GH" if self._highway_mode == "gh4" else "1Л → GTA")
        self.mode_btn.setCheckable(True)
        self.mode_btn.setChecked(self._highway_mode == "gh4")
        self.mode_btn.setFixedHeight(40)
        self.mode_btn.setToolTip("Переключить: 4 вертикальные дорожки под 4 верхние кнопки хитбокса ↔ 1 труба GTA")
        self.mode_btn.toggled.connect(self._toggle_highway_mode)
        hl.addWidget(self.mode_btn)

        self.mic_btn = QPushButton("● Mic")
        self.mic_btn.setCheckable(True)
        self.mic_btn.setFixedHeight(40)
        self.mic_btn.toggled.connect(self._toggle_mic)
        hl.addWidget(self.mic_btn)

        self.wave_btn = QPushButton("〰")
        self.wave_btn.setCheckable(True)
        self.wave_btn.setFixedHeight(40)
        self.wave_btn.setToolTip("Показать/скрыть волну на фоне")
        self.wave_btn.toggled.connect(lambda c: setattr(self, "_show_wave", c))
        hl.addWidget(self.wave_btn)

        self.snow_btn = QPushButton("❄")
        self.snow_btn.setCheckable(True)
        self.snow_btn.setChecked(True)
        self.snow_btn.setFixedHeight(40)
        self.snow_btn.setToolTip("Снежинки")
        self.snow_btn.toggled.connect(lambda c: setattr(self, "_show_snow", c))
        hl.addWidget(self.snow_btn)

        test_rza = QPushButton("✦ RZA")
        test_rza.setFixedHeight(40)
        test_rza.setToolTip("Запустить всратый звук (тест)")
        test_rza.clicked.connect(self._manual_test_rza)
        hl.addWidget(test_rza)

        hl.addStretch()

        od_hint_btn = self.haute42.overdrive_button if (self.haute42 and self.haute42.connected) else 12
        hint = QLabel(
            f"Q/W/E/R | Овердрайв: Shift / Enter / #{od_hint_btn} | F11"
            if self.duo_mode
            else "Соло | Space пауза | F11"
        )
        hint.setStyleSheet("color: #8292c4; font-size: 11px;")
        hl.addWidget(hint)

        if not AUDIO_OK:
            self.play_btn.setEnabled(False)
            self.sl_inst.setEnabled(False)
            self.sl_voc.setEnabled(False)
            self.sl_sfx.setEnabled(False)
            self.mic_btn.setEnabled(False)

        lay.addWidget(bar)

    # ── Жизненный цикл воспроизведения ────────────────────────────────────────
    def start(self) -> None:
        self.scorer.reset()
        if (
            AUDIO_OK
            and self.settings.get("auto_mic", True)
            and os.environ.get("QT_QPA_PLATFORM") != "offscreen"
            and has_working_mic()
            and not self.mic.active
        ):
            self.mic_btn.setChecked(True)

        if self.haute42 and self.haute42.connected and self.duo_mode:
            self.haute42.set_mode("game", oled_guard_fn=self._is_oled_safe)
            self.haute42.request_oled(f"P2: {self.p2_name}", "V BIT! S NOVYM!", f"BPM {self.chart.bpm:.0f}")

        if AUDIO_OK:
            self.audio.play()
            self._timer.start()
        else:
            self._fallback_play()
            self._timer.start()

    def _on_beat_offset_changed(self, ms: int) -> None:
        self.audio.beat_offset_s = ms / 1000.0
        self.settings["audio_offset_ms"] = int(ms)

    def _open_offset_calibrator(self) -> None:
        was_paused = self._paused
        if not was_paused:
            self._toggle_pause()
        dlg = AudioOffsetCalibDialog(haute42=self.haute42, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_offset_ms is not None:
            ms = int(np.clip(dlg.result_offset_ms, -150, 150))
            self.sl_beat_off.setValue(ms)
            self._spawn_popup(f"OFFSET {ms:+d}ms", QColor(76, 232, 255))
        if not was_paused and self._paused and not self._stopped:
            self._toggle_pause()

    def _toggle_highway_mode(self, is_gh4: bool) -> None:
        self._highway_mode = "gh4" if is_gh4 else "gta1"
        self.settings["highway_mode"] = self._highway_mode
        self.mode_btn.setText("4Л ↕ GH" if is_gh4 else "1Л → GTA")

    def restart_round(self) -> None:
        """Мгновенный перезапуск раунда без повторного чтения WAV и создания окна."""
        for n in self.chart.notes:
            n.hit_state = "pending"
            n.hold_state = "none"
        self._note_cursor = 0
        self._lyric_cursor = 0
        self.p2_score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfect_cnt = 0
        self.good_cnt = 0
        self.miss_cnt = 0
        self.rza_fails = 0
        self.miss_streak = 0
        self._active_holds.clear()
        self._hold_pts_total = 0
        self._last_hold_break_ts = 0.0
        self._approach_prox = [0.0, 0.0, 0.0, 0.0]
        self.audio.chord_boost = 1.0
        self.audio.reset_miss_state()
        self.hype = 0.0
        self._overdrive_until = 0.0
        self._od_shield = 0
        self._od_activations = 0
        self._p1_od_bonus = 0
        self._p1_prev_pts = 0
        self._roll_bonus_given.clear()
        self._roll_hits = 0
        self.last_rza_label = ""
        self.last_rza_ts = 0.0
        self._kb_events.clear()
        self._kb_pressed = [False, False, False, False]
        self._popups.clear()
        self._p1_popups.clear()
        self._smoke.clear()
        self.brawler.reset()
        self._stopped = False
        self._paused = False
        self._prev_li = -1
        self._trans_t = 0.0
        self._score_tick = 0
        self._last_tick_perf = time.perf_counter()
        self.play_btn.setText("⏸ Пауза")
        self.scorer.reset()
        if self.haute42 and self.haute42.connected and self.duo_mode:
            self.haute42.set_overdrive_active(False)
            self.haute42.set_hold_lanes([False, False, False, False])
            self.haute42.set_mode("game", oled_guard_fn=self._is_oled_safe)
        self.audio.seek(0.0)
        if AUDIO_OK:
            self.audio.play()
        self._timer.start()

    def _is_oled_safe(self) -> bool:
        """Разрешаем I2C-обновление OLED только если рядом нет ноты (±150 мс)."""
        pos = self._song_pos()
        notes = self.chart.notes
        for idx in range(self._note_cursor, len(notes)):
            n = notes[idx]
            if n.hit_state == "pending" and abs(n.time - pos) < 0.15:
                return False
            if n.time > pos + 0.2:
                break
        return True

    def _fallback_play(self) -> None:
        try:
            self._fallback_proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(self.inst_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._fallback_start_time = time.time()
        except FileNotFoundError:
            QMessageBox.critical(self, "Ошибка", "Не найден ffplay для фолбэка звука.")
            self._stop()

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        self.audio.pause()
        self.play_btn.setText("▶ Играть" if self._paused else "⏸ Пауза")
        if self.haute42 and self.haute42.connected:
            self.haute42.set_mode("paused" if self._paused else "game", oled_guard_fn=self._is_oled_safe)

    def _toggle_mic(self, on: bool) -> None:
        if on:
            self._mic_used = True
            self.mic.start()
            self.mic_btn.setText("● Mic ON")
        else:
            self.mic.stop()
            self.mic_btn.setText("● Mic")

    def _manual_test_rza(self) -> None:
        role = self.chart.role_at(self._song_pos()) if self.chart else "auto"
        lbl = self.audio.trigger_miss(tier=1, role=role, rza_cooldown_s=0.0)
        if lbl:
            self.last_rza_label = lbl
            self.last_rza_ts = time.perf_counter()
            self._spawn_popup(f"✦ {lbl}", QColor(255, 110, 80))

    def _song_pos(self) -> float:
        if AUDIO_OK:
            return self.audio.position
        return max(0.0, time.time() - self._fallback_start_time) if self._fallback_start_time > 0 else 0.0

    def _song_dur(self) -> float:
        return self.audio.duration if AUDIO_OK else self._fallback_dur

    def _stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._timer.stop()
        if AUDIO_OK:
            self.audio.stop()
        if self._fallback_proc:
            self._fallback_proc.kill()
            self._fallback_proc = None
        self.mic.stop()
        self.scorer.stop()

        if self.haute42 and self.haute42.connected:
            self.haute42.set_overdrive_active(False)
            self.haute42.set_hold_lanes([False, False, False, False])
            self.haute42.set_mode("idle")
            self.haute42.request_oled("FINISH!", f"SCORE {self.p2_score}", f"COMBO x{self.max_combo}")

        p1_score = round(self.scorer.session, 1) if self._mic_used else 0.0
        p1_od_bonus = int(self._p1_od_bonus) if self._mic_used else 0
        p1_points = (int(self.scorer.total_p1_points) + p1_od_bonus) if self._mic_used else 0
        total_notes = self.perfect_cnt + self.good_cnt + self.miss_cnt
        acc = ((self.perfect_cnt + self.good_cnt * 0.7) / total_notes * 100.0) if total_notes > 0 else 0.0
        synergy = 1000 if (self._mic_used and p1_score >= 45 and acc >= 70) else 0
        team_score = p1_points + self.p2_score + synergy

        summary = {
            "track_hash": self.data.get("file_hash", ""),
            "track_name": f"{self.data.get('artist', '')} — {self.data.get('title', '')}".strip(" —"),
            "p1_name": self.p1_name,
            "p2_name": self.p2_name,
            "p1_score": p1_score,
            "p1_points": p1_points,
            "p1_od_bonus": p1_od_bonus,
            "p1_rhythm": round(self.scorer.rhythm_avg, 1),
            "p1_coverage": round(self.scorer.coverage_avg, 1),
            "p1_word_match": self.scorer.word_verify_avg,
            "mic_used": self._mic_used,
            "p2_score": int(self.p2_score),
            "hold_pts": int(self._hold_pts_total),
            "od_activations": int(self._od_activations),
            "p2_accuracy": round(acc, 1),
            "max_combo": int(self.max_combo),
            "perfect": int(self.perfect_cnt),
            "good": int(self.good_cnt),
            "miss": int(self.miss_cnt),
            "rza_fails": int(self.rza_fails),
            "synergy_bonus": synergy,
            "team_score": int(team_score),
            "difficulty": self.diff.key,
            "difficulty_label": self.diff.label,
            "duo_mode": self.duo_mode,
            "tower_context": self.tower_context,
            "tower_victory": bool(getattr(self.brawler, "is_victory", False)),
        }
        self.session_finished.emit(summary)
        self.close()

    def closeEvent(self, event) -> None:
        if not self._stopped:
            self._stop()
        super().closeEvent(event)

    # ── Обработка ритма, ввода и анимации (50 Гц) ─────────────────────────────
    def _tick(self) -> None:
        now = time.perf_counter()
        dt = min(0.06, max(0.001, now - self._last_tick_perf))
        self._last_tick_perf = now

        pos = self._song_pos()
        dur = self._song_dur()

        if dur > 0:
            self._prog_frac = max(0.0, min(1.0, pos / dur))

        if self.mic.active:
            self._mic_wave = self.mic.waveform()

        self._score_tick += 1
        if self._score_tick >= 20 and self.mic.active and not self._paused:
            self._score_tick = 0
            buf_16k = self.mic.audio_window(2.4)
            self.scorer.score_audio(buf_16k, pos + self._sync_offset, playback_rms=self.audio.current_rms)
            for msg, rgb in self.scorer.consume_awards():
                for p in self._p1_popups:
                    p.y_shift += 20.0
                self._p1_popups.append(
                    HitPopup(
                        text=msg,
                        color=QColor(rgb[0], rgb[1], rgb[2]),
                        created_at=now,
                        x_offset=float(np.random.uniform(-6, 6)),
                    )
                )
                if len(self._p1_popups) > 3:
                    self._p1_popups.pop(0)

        od_now = self._is_overdrive(now)
        cur_p1_pts = int(self.scorer.total_p1_points)
        if cur_p1_pts > self._p1_prev_pts:
            delta_p1 = cur_p1_pts - self._p1_prev_pts
            self._p1_prev_pts = cur_p1_pts
            if od_now and self._mic_used:
                self._p1_od_bonus += delta_p1
        if self.scorer.vad_active and self.mic.active and not self._paused:
            self.hype = min(100.0, self.hype + dt * 3.8)
        if self.duo_mode and not self._paused:
            self._process_rhythm_step(pos, now, dt)

        # Синхронизируем статус Овердрайва для LED
        if self.haute42 and self.haute42.connected and self.duo_mode:
            self.haute42.set_overdrive_active(self._is_overdrive(now))

        self._update_animations(pos, now, dt)
        self.update()

        if AUDIO_OK:
            if dur > 0 and pos >= dur and not self.audio.is_playing:
                self._stop()
        else:
            if (self._fallback_proc and self._fallback_proc.poll() is not None) or (dur > 0 and pos >= dur):
                self._stop()

    def _is_overdrive(self, now: float) -> bool:
        return now < self._overdrive_until

    def _activate_overdrive(self, now: float) -> None:
        if self.hype < 50.0 or self._is_overdrive(now):
            return
        dur = 8.0 * (self.hype / 100.0)
        self._overdrive_until = now + max(5.0, dur)
        self._od_shield = 2
        self._od_activations += 1
        self.hype = 0.0
        self._car_glow = 1.6
        self._car_vy -= 210.0
        self.brawler.on_overdrive()
        self._spawn_popup("×2", QColor(255, 225, 65))
        if self.haute42 and self.haute42.connected:
            self.haute42.set_overdrive_active(True)
            self.haute42.request_oled("OVERDRIVE x2!!", "SHIELD ACTIVE", "KAACH!!")

    def _in_roll_zone(self, pos: float) -> Optional[int]:
        for zi, (zs, ze) in enumerate(self.chart.roll_zones):
            if zs <= pos <= ze:
                return zi
        return None

    def _process_rhythm_step(self, pos: float, now: float, dt: float = 0.016) -> None:
        good_s = (self.diff.good_ms * self._window_scale) / 1000.0
        perf_s = (self.diff.perfect_ms * self._window_scale) / 1000.0
        notes = self.chart.notes
        n_len = len(notes)

        # Обновляем скользящий указатель (избегаем перебора всех нот с 0 на каждом кадре)
        while self._note_cursor < n_len:
            cn = notes[self._note_cursor]
            if cn.hit_state != "pending" and cn.hold_state != "holding" and (cn.time + cn.duration) < pos - 0.35:
                self._note_cursor += 1
            else:
                break

        # Проверяем нажатие 5-й кнопки Овердрайва на Haute42
        if self.haute42 and self.haute42.connected:
            while not self.haute42.overdrive_events.empty():
                try:
                    self.haute42.overdrive_events.get_nowait()
                    self._activate_overdrive(now)
                except Exception:
                    break

        # Собираем нажатия и отпускания (is_down=True/False) с Haute42 и клавиатуры
        ev_list: list[tuple[int, float, bool]] = []
        if self.haute42 and self.haute42.connected:
            while not self.haute42.events.empty():
                try:
                    raw_ev = self.haute42.events.get_nowait()
                    if len(raw_ev) == 3:
                        ev_list.append(raw_ev)
                    else:
                        ev_list.append((raw_ev[0], raw_ev[1], True))
                except Exception:
                    break
        while self._kb_events:
            ev_list.append(self._kb_events.popleft())

        hw_pressed = (
            self.haute42.get_pressed_lanes()
            if (self.haute42 and self.haute42.connected)
            else [False, False, False, False]
        )
        lane_held = [bool(hw_pressed[i] or self._kb_pressed[i]) for i in range(4)]

        active_roll = self._in_roll_zone(pos)
        for lane_idx, ev_ts, is_down in ev_list:
            ev_pos = pos - max(0.0, min(0.08, now - ev_ts))
            if is_down:
                if active_roll is not None:
                    # В Roll-зоне перед дропом можно долбить любые кнопки — качаем гидравлику!
                    self._roll_hits += 1
                    pts = 35 * (2 if self._is_overdrive(now) else 1)
                    self.p2_score += pts
                    self.hype = min(100.0, self.hype + 3.2)
                    self.brawler.on_hit(lane_idx, strong=True, is_finisher=True, overdrive=self._is_overdrive(now))
                    self._spawn_popup(f"+{pts}", QColor(255, 220, 60))
                    continue

                # «Гидро-кач» (Whammy Bar): только для одиночного холда (не конфликтует с 2–4-кнопочным аккордом!)
                opp = 3 - lane_idx
                single_opp_hold = (
                    opp in self._active_holds
                    and lane_held[opp]
                    and len(self._active_holds) == 1
                    and self._active_holds[opp].chord_id == -1
                )
                has_note_here = False
                if single_opp_hold:
                    for idx_c in range(self._note_cursor, n_len):
                        cn = notes[idx_c]
                        if cn.hit_state == "pending" and cn.lane == lane_idx and abs(cn.time - ev_pos) <= good_s:
                            has_note_here = True
                            break
                        if cn.time > ev_pos + good_s + 0.1:
                            break
                if single_opp_hold and not has_note_here:
                    self._car_vtilt += (-160.0 if lane_idx < opp else 160.0)
                    self._car_vy -= 85.0
                    self.hype = min(100.0, self.hype + 4.5)
                    self.p2_score += 20
                    continue

                self._handle_lane_press(lane_idx, ev_pos, now, perf_s, good_s)
            else:
                # Отпускание кнопки: проверяем активный Hold (Sustain)
                held_note = self._active_holds.get(lane_idx)
                if held_note is not None and held_note.hold_state == "holding":
                    end_t = held_note.time + held_note.duration
                    if pos >= end_t - 0.14:
                        self._finish_hold(held_note, lane_idx)
                    elif pos >= held_note.time + 0.08:
                        self._break_hold(held_note, lane_idx, now)

        # Обновляем активные зажатия (Hold ticks & sparks)
        self._hold_tick_accum += dt
        tick_pts = False
        if self._hold_tick_accum >= 0.10:
            self._hold_tick_accum = 0.0
            tick_pts = True

        for lane_idx in list(self._active_holds.keys()):
            hn = self._active_holds[lane_idx]
            if hn.hold_state != "holding":
                self._active_holds.pop(lane_idx, None)
                continue
            end_t = hn.time + hn.duration
            if pos >= end_t - 0.12:
                self._finish_hold(hn, lane_idx)
            elif not lane_held[lane_idx] and pos >= hn.time + 0.10:
                self._break_hold(hn, lane_idx, now)
            else:
                # Держим тачку поднятой на гидравлике + неоновые искры
                self._car_vy -= 380.0 * dt
                self._car_glow = 1.0
                if tick_pts:
                    mult = min(4, 1 + self.combo // 8) * (2 if self._is_overdrive(now) else 1)
                    pts = 15 * mult
                    self.p2_score += pts
                    self._hold_pts_total += pts
                    self.hype = min(100.0, self.hype + 2.2)

        # Музыкальный драйв-буст минуса при удержании холда: +1 дБ на супер-аккорде (3–4), +0.5 дБ на обычном/двойном
        held_chord_cnt: dict[int, int] = {}
        for hn in self._active_holds.values():
            if hn.chord_id != -1:
                held_chord_cnt[hn.chord_id] = held_chord_cnt.get(hn.chord_id, 0) + 1
        if any(c >= 3 for c in held_chord_cnt.values()):
            self.audio.chord_boost = 1.12
        elif self._active_holds:
            self.audio.chord_boost = 1.06
        else:
            self.audio.chord_boost = 1.0

        # Завершение Roll-зоны бонусом при входе в дроп
        for zi, (_zs, ze) in enumerate(self.chart.roll_zones):
            if pos > ze and zi not in self._roll_bonus_given:
                self._roll_bonus_given.add(zi)
                if self._roll_hits >= 3:
                    bonus = 250 + min(500, self._roll_hits * 40)
                    self.p2_score += bonus
                    self._car_vy -= 260.0
                    self._spawn_popup(f"★ ДРОП! +{bonus}", QColor(255, 225, 65))
                self._roll_hits = 0

        # Проверяем просроченные ноты (с учётом аккордов целиком!)
        for idx in range(self._note_cursor, n_len):
            note = notes[idx]
            if note.hit_state != "pending":
                continue
            if note.time < pos - good_s:
                if note.chord_id != -1:
                    self._mark_chord_miss(note.chord_id, idx, now, "MISS", role=note.role)
                else:
                    note.hit_state = "miss"
                    self._register_miss(note.lane, now, "MISS", role=note.role)
            elif note.time > pos + good_s + 0.1:
                break

        # Расчёт приближения нот (0.0..1.0 за 0.55с до удара) для пульсации кнопок на экране и Haute42
        approach_prox = [0.0, 0.0, 0.0, 0.0]
        for idx in range(self._note_cursor, n_len):
            note = notes[idx]
            if note.hit_state != "pending":
                continue
            delta = note.time - pos
            if -0.06 <= delta <= 0.55:
                prox = 1.0 if delta <= 0.06 else max(0.0, 1.0 - (delta - 0.06) / 0.49)
                if prox > approach_prox[note.lane]:
                    approach_prox[note.lane] = prox
            elif delta > 0.58:
                break
        self._approach_prox = approach_prox

        # Подсветка ТОЛЬКО рабочих кнопок на Haute42 (плавная пульсация перед нажатием + Overdrive)
        if self.haute42 and self.haute42.connected:
            holding_mask = [lane_idx in self._active_holds for lane_idx in range(4)]
            self.haute42.set_hold_lanes(holding_mask)
            self.haute42.set_lane_approach(approach_prox, od_ready=(self.hype >= 50.0))

            total = self.perfect_cnt + self.good_cnt + self.miss_cnt
            acc = int((self.perfect_cnt + self.good_cnt * 0.7) / total * 100) if total else 100
            if self._is_overdrive(now):
                status_word = "OVERDRIVE x2!!"
            elif self.audio.sabotage_level > 0.15:
                status_word = "VSRATO!!"
            else:
                status_word = f"COMBO x{self.combo}" if self.combo >= 3 else "V BIT!"
            self.haute42.request_oled(
                f"{self.p2_name[:10]} x{self.combo}",
                f"PTS {self.p2_score} ({acc}%)",
                status_word,
            )

    def _finish_hold(self, note: BeatNote, lane_idx: int) -> None:
        note.hold_state = "done"
        self._active_holds.pop(lane_idx, None)
        mult = min(4, 1 + self.combo // 8) * (2 if self._is_overdrive(time.perf_counter()) else 1)
        bonus = 120 * mult
        self.p2_score += bonus
        self._hold_pts_total += bonus
        self.hype = min(100.0, self.hype + 6.0)
        self.brawler.on_hit(lane_idx, strong=True, is_finisher=True, overdrive=self._is_overdrive(time.perf_counter()))
        self._spawn_popup(f"+{bonus}", QColor(76, 232, 255))

    def _break_hold(self, note: BeatNote, lane_idx: int, now: float) -> None:
        note.hold_state = "broken"
        self._active_holds.pop(lane_idx, None)
        # Мягкий срыв холда (1 раз на 0.18с при отпускании аккорд-холда) — без спама RZA и без порчи бита для Игрока 1
        if (now - self._last_hold_break_ts) >= 0.18:
            self._last_hold_break_ts = now
            self.audio.trigger_soft_duck(0.20)
            self._spawn_popup("EARLY", QColor(255, 165, 110))

    def _mark_chord_miss(self, chord_id: int, start_idx: int, now: float, title: str, role: str) -> None:
        notes = self.chart.notes
        first_lane = notes[start_idx].lane
        for k in range(max(0, start_idx - 4), min(len(notes), start_idx + 6)):
            if notes[k].chord_id == chord_id and notes[k].hit_state == "pending":
                notes[k].hit_state = "miss"
        self._register_miss(first_lane, now, title, role=role)

    def _handle_lane_press(self, lane_idx: int, press_pos: float, now: float, perf_s: float, good_s: float) -> None:
        notes = self.chart.notes
        n_len = len(notes)
        # 1. Ищем ближайшую ожидающую ноту в нужной линии (с +35мс прощением «позднего пальца» на 3–4-кнопочных аккордах!)
        best_note: Optional[BeatNote] = None
        best_err = 999.0
        for idx in range(self._note_cursor, n_len):
            n = notes[idx]
            if n.hit_state != "pending":
                continue
            err = abs(n.time - press_pos)
            eff_good = good_s
            if n.lane == lane_idx and n.chord_id != -1 and good_s < err <= good_s + 0.040:
                grp_n = 0
                grp_hit = 0
                for k in range(max(0, idx - 4), min(n_len, idx + 6)):
                    gn = notes[k]
                    if gn.chord_id == n.chord_id:
                        grp_n += 1
                        if gn.hit_state in ("perfect", "good"):
                            grp_hit += 1
                if grp_n >= 3 and grp_hit >= 1:
                    eff_good = good_s + 0.040
            if n.lane == lane_idx and err <= eff_good and err < best_err:
                best_err = err
                best_note = n
            if n.time > press_pos + good_s + 0.12:
                break

        if best_note is not None:
            is_perf = best_err <= perf_s
            best_note.hit_state = "perfect" if is_perf else "good"
            if is_perf:
                self.perfect_cnt += 1
            else:
                self.good_cnt += 1
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            self.miss_streak = 0

            mult = min(4, 1 + self.combo // 8) * (2 if self._is_overdrive(now) else 1)
            pts = (150 if is_perf else 90) * mult
            self.p2_score += pts
            self.hype = min(100.0, self.hype + (4.5 if is_perf else 2.8))
            self.audio.trigger_hit(self.combo)

            if best_note.duration >= 0.38:
                best_note.hold_state = "holding"
                self._active_holds[lane_idx] = best_note

            if self.haute42 and self.haute42.connected:
                self.haute42.flash_hit(lane_idx, is_perf)

            self.brawler.on_hit(
                lane_idx,
                strong=is_perf,
                is_chord=(best_note.chord_id != -1),
                overdrive=self._is_overdrive(now),
            )
            if is_perf:
                self._spawn_popup(f"+{pts}", QColor(255, 225, 60))
            else:
                self._spawn_popup(f"+{pts}", QColor(45, 240, 140))
            return

        # 2. Если нажата НЕ та кнопка, когда другая нота как раз в окне
        wrong_idx = -1
        for idx in range(self._note_cursor, n_len):
            n = notes[idx]
            if n.hit_state != "pending":
                continue
            if abs(n.time - press_pos) <= good_s:
                wrong_idx = idx
                break
            if n.time > press_pos + good_s + 0.1:
                break

        if wrong_idx >= 0:
            wt = notes[wrong_idx]
            if wt.chord_id != -1:
                self._mark_chord_miss(wt.chord_id, wrong_idx, now, "MISS", role=wt.role)
            else:
                wt.hit_state = "miss"
                self._register_miss(lane_idx, now, "MISS", role=wt.role)
        else:
            # Нажатие «в молоко» между битами (учитываем тумблер «Мягкий спам»)
            self.p2_score = max(0, self.p2_score - 25)
            if self._soft_spam:
                self._spawn_popup("−25", QColor(255, 165, 95))
            else:
                idle_role = self.chart.role_at(press_pos) if self.chart else "auto"
                self._register_miss(lane_idx, now, "MISS", count_miss_note=False, role=idle_role)

    def _register_miss(
        self,
        lane_idx: int,
        now: float,
        title: str,
        count_miss_note: bool = True,
        role: str = "auto",
    ) -> None:
        # Анти-RZA щит во время Овердрайва!
        if self._is_overdrive(now) and self._od_shield > 0:
            self._od_shield -= 1
            self._spawn_popup("SHIELD", QColor(255, 225, 65))
            return

        prev_combo = self.combo
        if count_miss_note:
            self.miss_cnt += 1
        self.combo = 0
        self.miss_streak += 1

        # Лестница всратости (комедийный тайминг вместо спама):
        # 1-й промах -> тихо (только duck), 2-й -> лёгкий RZA без саботажа, 3+ или срыв комбо >=10 -> RZA Moment!
        if self.miss_streak >= 3 or prev_combo >= 10:
            tier = 2
        elif self.miss_streak == 2:
            tier = 1
        else:
            tier = 0
        self.brawler.on_miss(heavy=(tier >= 2))

        rza_label = self.audio.trigger_miss(tier=tier, role=role)
        if rza_label:
            self.rza_fails += 1
            self.last_rza_label = rza_label
            self.last_rza_ts = now
            self._car_shake = 0.8 if tier >= 2 else 0.4
            self._car_vtilt += float(np.random.choice([-95.0, 95.0]))
            self._spawn_smoke(5 if tier >= 2 else 2)

        if self.haute42 and self.haute42.connected:
            self.haute42.flash_miss(lane_idx)
        self._spawn_popup("MISS", QColor(255, 110, 125))

    def _bounce_car(self, lane_idx: int, strong: bool) -> None:
        k = 1.25 if strong else 0.90
        self._car_glow = 1.0
        if lane_idx == 0:      # LEFT
            self._car_vx -= 140.0 * k
            self._car_vtilt -= 125.0 * k
            self._car_vy -= 95.0 * k
        elif lane_idx == 1:    # DOWN
            self._car_vy += 170.0 * k
        elif lane_idx == 2:    # UP
            self._car_vy -= 260.0 * k
        elif lane_idx == 3:    # RIGHT
            self._car_vx += 140.0 * k
            self._car_vtilt += 125.0 * k
            self._car_vy -= 95.0 * k

    def _spawn_popup(self, text: str, color: QColor) -> None:
        for p in self._popups:
            p.y_shift -= 22.0
        self._popups.append(
            HitPopup(text=text, color=color, created_at=time.perf_counter(), x_offset=0.0)
        )
        if len(self._popups) > 2:
            self._popups.pop(0)

    def _spawn_smoke(self, count: int) -> None:
        for _ in range(count):
            self._smoke.append(
                SmokePuff(
                    x=float(np.random.uniform(-35, 35)),
                    y=float(np.random.uniform(-10, 10)),
                    vx=float(np.random.uniform(-45, 25)),
                    vy=float(np.random.uniform(-75, -30)),
                    r=float(np.random.uniform(7, 16)),
                    alpha=0.85,
                    color=QColor(160, 190, 120) if self.miss_streak >= 3 else QColor(180, 180, 195),
                )
            )
        if len(self._smoke) > 24:
            self._smoke = self._smoke[-24:]

    def _update_animations(self, pos: float, now: float, dt: float) -> None:
        if isinstance(self.brawler, TekkenArena):
            self.brawler.update(
                pos, dt,
                is_holding=bool(self._active_holds),
                overdrive=self._is_overdrive(now),
                paused=self._paused,
                p1_rapping=bool(self.mic.active and self.scorer.vad_active),
            )
            if self.brawler.hardcore_ko and self.brawler.is_defeat and not self._stopped:
                self._stop()
                return
        else:
            self.brawler.update(
                pos, dt,
                is_holding=bool(self._active_holds),
                overdrive=self._is_overdrive(now),
                paused=self._paused,
            )
        # Пружинная физика лоурайдера
        self._car_vy += (-self._car_y * 75.0 - self._car_vy * 10.0) * dt
        self._car_y += self._car_vy * dt
        self._car_vx += (-self._car_x * 65.0 - self._car_vx * 9.0) * dt
        self._car_x += self._car_vx * dt
        self._car_vtilt += (-self._car_tilt * 80.0 - self._car_vtilt * 9.5) * dt
        self._car_tilt += self._car_vtilt * dt
        self._car_shake = max(0.0, self._car_shake - dt * 2.4)
        self._car_glow = max(0.0, self._car_glow - dt * 3.0)

        # Дым из выхлопа / капота при промахах
        alive_smoke: list[SmokePuff] = []
        for sp in self._smoke:
            sp.x += sp.vx * dt
            sp.y += sp.vy * dt
            sp.r += 16.0 * dt
            sp.alpha -= 1.2 * dt
            if sp.alpha > 0.04:
                alive_smoke.append(sp)
        self._smoke = alive_smoke

        self._popups = [p for p in self._popups if (now - p.created_at) < 0.85]
        self._p1_popups = [p for p in self._p1_popups if (now - p.created_at) < 1.25]

        # Снег
        if self._show_snow:
            for fl in self._snow:
                fl.y += fl.vy * dt
                fl.x += (fl.vx + 0.01 * math.sin(now * 1.4 + fl.phase)) * dt
                if fl.y > 1.02:
                    fl.y = -0.02
                if fl.x < -0.02:
                    fl.x = 1.02
                elif fl.x > 1.02:
                    fl.x = -0.02

    # ── Клавиатурный фолбэк и горячие клавиши ────────────────────────────────
    _KEY_LANE_MAP = {
        Qt.Key.Key_Q: 0,
        Qt.Key.Key_Left: 0,
        Qt.Key.Key_W: 1,
        Qt.Key.Key_Down: 1,
        Qt.Key.Key_E: 2,
        Qt.Key.Key_Up: 2,
        Qt.Key.Key_R: 3,
        Qt.Key.Key_Right: 3,
    }

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.isAutoRepeat():
            return
        k = e.key()
        now = time.perf_counter()
        if k in self._KEY_LANE_MAP and self.duo_mode:
            lane = self._KEY_LANE_MAP[k]
            self._kb_pressed[lane] = True
            self._kb_events.append((lane, now, True))
            return
        if k in (Qt.Key.Key_Shift, Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.duo_mode:
            self._activate_overdrive(now)
            return
        if k == Qt.Key.Key_Space:
            self._toggle_pause()
        elif k == Qt.Key.Key_Escape:
            self._stop()
        elif k == Qt.Key.Key_BracketLeft:
            self.sl_sync.setValue(max(self.sl_sync.minimum(), self.sl_sync.value() - 20))
        elif k == Qt.Key.Key_BracketRight:
            self.sl_sync.setValue(min(self.sl_sync.maximum(), self.sl_sync.value() + 20))
        elif k == Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()

    def keyReleaseEvent(self, e: QKeyEvent) -> None:
        if e.isAutoRepeat():
            return
        k = e.key()
        if k in self._KEY_LANE_MAP:
            lane = self._KEY_LANE_MAP[k]
            self._kb_pressed[lane] = False
            if self.duo_mode:
                self._kb_events.append((lane, time.perf_counter(), False))

    # ── Отрисовка сцены ───────────────────────────────────────────────────────
    def _bass_pulse(self, pos: float) -> float:
        env = self.chart.bass_env
        if env is None or len(env) == 0:
            return 0.0
        idx = max(0, min(len(env) - 1, int(pos * self.chart.env_sr)))
        return float(min(1.0, env[idx]))

    def _ensure_bg_pixmap(self, W: int, draw_h: int) -> QPixmap:
        if self._bg_pixmap is not None and self._bg_size == (W, draw_h):
            return self._bg_pixmap
        pm = QPixmap(W, draw_h)
        p = QPainter(pm)
        bg = QLinearGradient(0, 0, 0, draw_h)
        bg.setColorAt(0.0, QColor(7, 11, 28))
        bg.setColorAt(0.55, QColor(12, 19, 44))
        bg.setColorAt(1.0, QColor(8, 24, 34))
        p.fillRect(0, 0, W, draw_h, QBrush(bg))

        # Запекаем провод гирлянды один раз на ресайз вместо перерисовки каждый кадр
        n_bulbs = 16
        pts: list[QPointF] = []
        wire = QPainterPath()
        for i in range(n_bulbs + 1):
            x = W * i / n_bulbs
            y = 4.0 + 10.0 * abs(math.sin(i * 0.72))
            pts.append(QPointF(x, y))
            if i == 0:
                wire.moveTo(x, y)
            else:
                wire.lineTo(x, y)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(40, 65, 55), 2))
        p.drawPath(wire)
        p.end()
        self._bg_pixmap = pm
        self._bg_size = (W, draw_h)
        self._garland_pts = pts[1:-1]
        return pm

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        W, H = self.width(), self.height()
        draw_h = max(120, H - 84)
        prog_y = draw_h - 5
        pos = self._song_pos()
        now = time.perf_counter()
        pulse = self._bass_pulse(pos)
        sab = self.audio.sabotage_level

        # 1. Быстрый блит закэшированного фона (без QLinearGradient и CSS на каждом кадре)
        painter.drawPixmap(0, 0, self._ensure_bg_pixmap(W, draw_h))
        # Полоса прогресса рисуется нативно через fillRect (вместо тормозного setStyleSheet 60 раз/сек!)
        painter.fillRect(0, prog_y, W, 5, QColor(26, 34, 61))
        if self._prog_frac > 0.001:
            fw = int(W * self._prog_frac)
            painter.fillRect(0, prog_y, fw, 5, QColor(45, 240, 138))

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # 2. Опциональная пульсирующая волна минусовки на фоне текста
        if self._show_wave and len(self.chart.bass_env) > 4:
            self._paint_wave_bg(painter, W, prog_y, pos)

        # 3. Лёгкая гирлянда + верхние карточки игроков
        self._paint_garland(painter, now, pulse)
        self._paint_header_cards(painter, W, pos, sab)

        # 4–5. В вертикальном режиме GH (4 верхние кнопки хитбокса):
        #     Слева — текст караоке + лоурайдер, справа — высокая вертикальная дорога на 4 линии!
        lyrics_top = 106
        if self.duo_mode and self._highway_mode != "gta1":
            hw_w = min(460, max(350, int(W * 0.39)))
            hw_x = W - hw_w - 16
            left_x = 16
            left_w = max(320, hw_x - left_x - 14)
            stage_top = int(lyrics_top + (prog_y - lyrics_top) * 0.56)

            self._paint_lyrics(painter, left_w, lyrics_top, stage_top - 8, pos + self._sync_offset, x0=left_x, compact=True)
            if pos < 2.2:
                self._paint_countdown(painter, left_w, lyrics_top, pos, x0=left_x)

            # Карточка с лоурайдером в левом нижнем углу
            car_h = prog_y - stage_top - 10
            if car_h >= 110:
                painter.setPen(QPen(QColor(180, 65, 85) if sab > 0.45 else QColor(50, 75, 130), 2))
                painter.setBrush(QColor(17, 23, 44, 235))
                painter.drawRoundedRect(QRectF(left_x, stage_top, left_w, car_h), 14, 14)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(215, 232, 255, 50))
                painter.drawRect(QRectF(left_x + 2, prog_y - 26, left_w - 4, 14))
                self._paint_santa_lowrider(painter, left_x, stage_top, left_w, car_h, pulse, sab, now)

            # Правая высокая вертикальная дорожка GH4
            self._paint_highway_gh4_vertical(painter, hw_x, lyrics_top, hw_w, prog_y - lyrics_top - 10, pos, now, pulse, sab)
        else:
            lyrics_bot = int(prog_y * 0.56) if self.duo_mode else (prog_y - 60)
            self._paint_lyrics(painter, W, lyrics_top, lyrics_bot, pos + self._sync_offset)
            if pos < 2.2:
                self._paint_countdown(painter, W, lyrics_top, pos)
            if self.duo_mode:
                stage_top = int(prog_y * 0.56)
                self._paint_lowrider_stage(painter, W, stage_top, prog_y, pos, now, pulse, sab)

        # 6. Падающий снег поверх фона (минимум точек под OBS)
        if self._show_snow:
            painter.setPen(Qt.PenStyle.NoPen)
            for fl in self._snow:
                painter.setBrush(QColor(235, 245, 255, fl.alpha))
                painter.drawEllipse(QPointF(fl.x * W, fl.y * prog_y), fl.r, fl.r)

        painter.end()

    def _paint_wave_bg(self, painter: QPainter, W: int, draw_h: int, pos: float) -> None:
        env = self.chart.bass_env
        sr_e = self.chart.env_sr
        c = int(pos * sr_e)
        half = int(5.0 * sr_e)
        seg = env[max(0, c - half) : min(len(env), c + half)]
        if len(seg) < 2:
            return
        mid = int(draw_h * 0.34)
        amp = draw_h * 0.11
        n = len(seg)
        p_up = QPainterPath()
        p_dn = QPainterPath()
        for i, v in enumerate(seg):
            x = W * i / n
            dy = float(v) * amp
            if i == 0:
                p_up.moveTo(x, mid - dy)
                p_dn.moveTo(x, mid + dy)
            else:
                p_up.lineTo(x, mid - dy)
                p_dn.lineTo(x, mid + dy)
        painter.setPen(QPen(QColor(76, 232, 255, 45), 2))
        painter.drawPath(p_up)
        painter.drawPath(p_dn)

    def _paint_garland(self, painter: QPainter, now: float, pulse: float) -> None:
        bulb_colors = (
            QColor(255, 65, 90),
            QColor(45, 240, 140),
            QColor(255, 217, 61),
            QColor(76, 232, 255),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        for i, pt in enumerate(self._garland_pts, 1):
            col = bulb_colors[i & 3]
            twinkle = 0.60 + 0.40 * math.sin(now * 4.0 + i * 0.9) + pulse * 0.2
            a = max(80, min(255, int(195 * twinkle)))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), a))
            painter.drawEllipse(pt, 4.5, 4.5)

    def _paint_header_cards(self, painter: QPainter, W: int, pos: float, sab: float) -> None:
        top_y = 22
        card_h = 76
        margin = 16
        gap = 12
        card_w = max(220, (W - 2 * margin - 2 * gap) // 3)
        now_p1 = time.perf_counter()
        od_active = self._is_overdrive(now_p1)

        def draw_card(x: int, border: QColor):
            painter.setPen(QPen(border, 2.0 if od_active else 1.5))
            painter.setBrush(QColor(13, 18, 38, 215))
            painter.drawRoundedRect(QRectF(x, top_y, card_w, card_h), 10, 10)

        # Карточка 1: Игрок 1 (Караоке)
        vad_glow = QColor(45, 240, 140, 220) if (self.mic.active and self.scorer.vad_active) else QColor(76, 232, 255, 160)
        draw_card(margin, QColor(255, 217, 61, 230) if od_active else vad_glow)
        painter.setFont(self._f_hud_nm)
        painter.setPen(QColor(76, 232, 255))
        vad_tag = "  ● ГОЛОС" if (self.mic.active and self.scorer.vad_active) else ("  ○ MIC" if self.mic.active else "")
        painter.drawText(margin + 12, top_y + 22, f"♪ {self.p1_name[:15]}{vad_tag}")
        painter.setFont(self._f_hud_pt)
        painter.setPen(QColor(255, 225, 95) if od_active else QColor(255, 255, 255))
        p1_disp_pts = int(self.scorer.total_p1_points) + int(self._p1_od_bonus)
        p1_str = f"{p1_disp_pts:,} pts" + (" ×2" if od_active else "") if self._mic_used else "Караоке"
        painter.drawText(margin + 12, top_y + 46, p1_str)
        painter.setFont(self._f_hud_sm)
        painter.setPen(QColor(160, 180, 225))
        wv = self.scorer.word_verify_avg
        wv_part = f" | Слова {wv:.0f}%" if wv >= 0 else ""
        sub1 = (
            f"Флоу {self.scorer.rhythm_avg:.0f}% | Актив {self.scorer.coverage_avg:.0f}%{wv_part}"
            if self._mic_used
            else "Mic выкл."
        )
        painter.drawText(margin + 12, top_y + 64, sub1)

        if self._p1_popups:
            pop = self._p1_popups[-1]
            age = (now_p1 - pop.created_at) / 1.25
            a = max(0, min(255, int((1.0 - age) * 255)))
            c = QColor(pop.color.red(), pop.color.green(), pop.color.blue(), a)
            painter.setFont(self._f_hud_md)
            painter.setPen(c)
            painter.drawText(
                QRectF(margin + card_w - 175, top_y + 6 - age * 5, 165, 20),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                pop.text,
            )

        if self.mic.active and len(self._mic_wave) > 4:
            mw_x = margin + card_w - 92
            mw_y = top_y + 40
            path = QPainterPath()
            mx = float(np.max(np.abs(self._mic_wave))) + 1e-5
            step_w = 80.0 / len(self._mic_wave)
            for idx_w, v in enumerate(self._mic_wave[::3]):
                px = mw_x + idx_w * step_w * 3
                py = mw_y - (float(v) / mx) * 18.0
                if idx_w == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            painter.setPen(QPen(QColor(76, 232, 255, 210), 1.6))
            painter.drawPath(path)

        # Карточка 2: Командный дуэт + чистая шкала Hype
        cx = margin + card_w + gap
        c2_border = QColor(76, 232, 255) if od_active else QColor(255, 217, 61)
        draw_card(cx, c2_border)
        track_title = f"{self.data.get('artist', '')} — {self.data.get('title', '')}".strip(" —")
        painter.setFont(self._f_hud_sm)
        painter.setPen(QColor(180, 198, 240))
        painter.drawText(
            QRect(cx + 8, top_y + 4, card_w - 16, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"{track_title[:30]}  •  {self.chart.bpm:.0f} BPM",
        )
        team_pts = self.p2_score + (p1_disp_pts if self._mic_used else 0)
        painter.setFont(self._f_hud_tm)
        painter.setPen(QColor(255, 217, 61))
        painter.drawText(
            QRect(cx + 8, top_y + 18, card_w - 16, 26),
            Qt.AlignmentFlag.AlignCenter,
            f"{team_pts:,} PTS",
        )
        painter.setFont(self._f_hud_smb)
        if od_active:
            rem_od = max(0.0, self._overdrive_until - now_p1)
            painter.setPen(QColor(255, 225, 65))
            vibe = f"OVERDRIVE ×2  •  {rem_od:.1f}с"
        else:
            painter.setPen(QColor(45, 240, 140))
            vibe = f"×{min(4, 1 + self.combo // 8)}"
        painter.drawText(QRect(cx + 8, top_y + 43, card_w - 16, 15), Qt.AlignmentFlag.AlignCenter, vibe)

        # Компактная шкала Hype (Overdrive)
        hb_x, hb_y, hb_w, hb_h = cx + 12, top_y + 59, card_w - 24, 12
        painter.setPen(QPen(QColor(55, 72, 120), 1))
        painter.setBrush(QColor(18, 25, 50))
        painter.drawRoundedRect(QRectF(hb_x, hb_y, hb_w, hb_h), 6, 6)
        if od_active:
            fill_frac = max(0.0, min(1.0, (self._overdrive_until - now_p1) / 8.0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 217, 61))
            painter.drawRoundedRect(QRectF(hb_x + 1, hb_y + 1, max(4.0, (hb_w - 2) * fill_frac), hb_h - 2), 5, 5)
            hb_txt = "×2"
        else:
            fill_frac = max(0.0, min(1.0, self.hype / 100.0))
            if fill_frac > 0.01:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(255, 217, 61) if self.hype >= 50.0 else QColor(45, 240, 140))
                painter.drawRoundedRect(QRectF(hb_x + 1, hb_y + 1, max(4.0, (hb_w - 2) * fill_frac), hb_h - 2), 5, 5)
            od_btn = self.haute42.overdrive_button if (self.haute42 and self.haute42.connected) else None
            od_hint = f"Shift / #{od_btn}" if od_btn is not None else "Shift / Enter"
            hb_txt = f"READY [{od_hint}]" if self.hype >= 50.0 else f"{self.hype:.0f}%"
        painter.setFont(self._f_hud_sm)
        painter.setPen(QColor(0, 0, 0, 210))
        painter.drawText(QRectF(hb_x + 1, hb_y, hb_w, hb_h + 2), Qt.AlignmentFlag.AlignCenter, hb_txt)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(QRectF(hb_x, hb_y - 1, hb_w, hb_h + 2), Qt.AlignmentFlag.AlignCenter, hb_txt)

        # Карточка 3: Игрок 2 (Haute42 Бит)
        rx = cx + card_w + gap
        draw_card(rx, QColor(255, 217, 61, 230) if od_active else QColor(45, 240, 140, 170))
        hw_badge = "● Haute42" if (self.haute42 and self.haute42.connected) else "⌨ Клава"
        painter.setFont(self._f_hud_nm)
        painter.setPen(QColor(45, 240, 140))
        painter.drawText(rx + 12, top_y + 22, f"♦ {self.p2_name[:14]}  [{hw_badge}]")
        painter.setFont(self._f_hud_pt)
        painter.setPen(QColor(255, 225, 95) if od_active else QColor(255, 255, 255))
        painter.drawText(rx + 12, top_y + 46, f"{self.p2_score:,} pts" + (" ×2" if od_active else ""))
        total = self.perfect_cnt + self.good_cnt + self.miss_cnt
        acc = ((self.perfect_cnt + self.good_cnt * 0.7) / total * 100.0) if total else 100.0
        painter.setFont(self._f_hud_smb)
        painter.setPen(QColor(255, 217, 61) if self.combo >= 5 else QColor(180, 195, 230))
        painter.drawText(rx + 12, top_y + 64, f"Комбо x{self.combo} (макс {self.max_combo})  |  Точн. {acc:.0f}%")

    def _paint_countdown(self, painter: QPainter, W: int, top_y: int, pos: float, x0: int = 0) -> None:
        rem = 2.2 - pos
        txt = "★ ПОГНАЛИ! ★" if rem < 0.5 else f"❄ ПРИГОТОВЬТЕСЬ: {int(math.ceil(rem))} ❄"
        painter.setFont(self._f_countdown)
        painter.setPen(QColor(255, 217, 61, 230))
        painter.drawText(QRect(x0, top_y, W, 32), Qt.AlignmentFlag.AlignCenter, txt)

    def _paint_lyrics(self, painter: QPainter, W: int, top_y: int, bot_y: int, pos: float, x0: int = 0, compact: bool = False) -> None:
        if not self.lines:
            painter.setFont(self._f_empty_lyric)
            painter.setPen(QColor(200, 215, 245))
            painter.drawText(QRect(x0, top_y, W, bot_y - top_y), Qt.AlignmentFlag.AlignCenter, "♪ Фристайл / Инструментал ❄")
            return

        # Скользящий указатель строк (без O(N_words) на каждом кадре)
        n_lines = len(self.lines)
        if self._lyric_cursor >= n_lines or (self._lyric_cursor > 0 and self.lines[self._lyric_cursor][0]["start"] > pos):
            self._lyric_cursor = 0
        while self._lyric_cursor + 1 < n_lines and self.lines[self._lyric_cursor + 1][0]["start"] <= pos:
            self._lyric_cursor += 1
        li = self._lyric_cursor
        wi = -1
        for w_i, w in enumerate(self.lines[li]):
            if w["start"] <= pos:
                wi = w_i
            else:
                break

        now_real = time.monotonic()
        if li != self._prev_li and self._prev_li >= 0:
            self._trans_t = now_real
        self._prev_li = li
        elapsed = now_real - self._trans_t
        trans_alpha = min(1.0, elapsed / max(self._TRANS_DUR, 0.001))

        cy = (top_y + bot_y) // 2 - 4
        sabotage_glitch = self._battle_sabotage and self.duo_mode and self.miss_streak >= 3
        glitch_dx = int(math.sin(now_real * 52.0) * 6.0) if sabotage_glitch else 0

        def word_alpha(is_main: bool, opacity: float = 1.0) -> int:
            a = int(255 * min(1.0, trans_alpha * 2)) if is_main else int(255 * opacity)
            return max(0, min(255, a))

        def draw_line(idx: int, y: int, main: bool, opacity: float = 1.0):
            if idx < 0 or idx >= n_lines:
                return
            ck = (idx, main, compact)
            cached = self._lyric_cache.get(ck)
            if cached is None:
                line = self.lines[idx]
                if compact:
                    main_font = self._f_lyric_main_v if main else self._f_lyric_sub_v
                    adlib_font = self._f_lyric_adlib_v if main else self._f_lyric_adlib_sub_v
                    main_fm = self._fm_lyric_main_v if main else self._fm_lyric_sub_v
                    adlib_fm = self._fm_lyric_adlib_v if main else self._fm_lyric_adlib_sub_v
                else:
                    main_font = self._f_lyric_main if main else self._f_lyric_sub
                    adlib_font = self._f_lyric_adlib if main else self._f_lyric_adlib_sub
                    main_fm = self._fm_lyric_main if main else self._fm_lyric_sub
                    adlib_fm = self._fm_lyric_adlib if main else self._fm_lyric_adlib_sub
                total_w = 0
                parts = []
                for w in line:
                    text = w["word"] + " "
                    is_adlib = text.strip().startswith(("(", "["))
                    font = adlib_font if is_adlib else main_font
                    fm = adlib_fm if is_adlib else main_fm
                    adv = fm.horizontalAdvance(text)
                    parts.append(
                        {"text": text, "is_adlib": is_adlib, "font": font, "fm": fm, "adv": adv, "start": w["start"], "end": w["end"]}
                    )
                    total_w += adv
                cached = (total_w, parts)
                self._lyric_cache[ck] = cached
            total_w, parts = cached

            # Если строка в левой узкой колонке чуть шире области — масштабируем аккуратно по горизонтали
            max_line_w = max(120, W - 24)
            scale_x = min(1.0, max_line_w / max(1, total_w))
            draw_total_w = int(total_w * scale_x)
            x_start = x0 + (W - draw_total_w) // 2 + (glitch_dx if main else 0)
            painter.save()
            if scale_x < 0.995:
                painter.translate(x_start, y)
                painter.scale(scale_x, 1.0)
                x = 0
                y_draw = 0
            else:
                x = x_start
                y_draw = y

            base_a = word_alpha(main, opacity)
            for i, part in enumerate(parts):
                painter.setFont(part["font"])
                painter.setPen(QPen(QColor(0, 0, 0, int(base_a * 0.55))))
                painter.drawText(x + 2, y_draw + 2, part["text"])

                if main:
                    if i < wi:
                        painter.setPen(QPen(QColor(110, 125, 165, base_a)))
                        painter.drawText(x, y_draw, part["text"])
                    elif i == wi:
                        painter.setPen(QPen(QColor(150, 130, 35, base_a)))
                        painter.drawText(x, y_draw, part["text"])
                        pct = max(0.0, min(1.0, (pos - part["start"]) / max(0.001, part["end"] - part["start"])))
                        fill_w = int(part["adv"] * pct)
                        if fill_w > 0:
                            painter.save()
                            fm = part["fm"]
                            painter.setClipRect(QRect(x, y_draw - fm.ascent() - 4, fill_w, fm.height() + 8))
                            painter.setPen(QPen(QColor(255, 224, 55, base_a)))
                            painter.drawText(x, y_draw, part["text"])
                            painter.restore()
                    else:
                        if i == wi + 1:
                            pre = max(0.0, min(1.0, 1.0 - (part["start"] - pos) / 0.5))
                            col = QColor(int(215 + pre * 40), int(220 + pre * 5), int(245 - pre * 105), base_a)
                        else:
                            col = QColor(145, 155, 185, base_a) if part["is_adlib"] else QColor(220, 228, 250, base_a)
                        painter.setPen(QPen(col))
                        painter.drawText(x, y_draw, part["text"])
                else:
                    col = (
                        QColor(115, 125, 160, base_a)
                        if idx < li
                        else (QColor(160, 175, 200, base_a) if part["is_adlib"] else QColor(165, 182, 225, base_a))
                    )
                    painter.setPen(QPen(col))
                    painter.drawText(x, y_draw, part["text"])
                x += part["adv"]
            painter.restore()

        prev_op = 1.0 - trans_alpha if elapsed < self._TRANS_DUR else 1.0
        dy_p = 32 if compact else 38
        dy_n = 36 if compact else 44
        dy_n2 = 64 if compact else 76
        draw_line(li - 1, cy - dy_p, False, prev_op)
        draw_line(li, cy, True)
        draw_line(li + 1, cy + dy_n, False)
        draw_line(li + 2, cy + dy_n2, False, 0.6)

    def _paint_lowrider_stage(
        self,
        painter: QPainter,
        W: int,
        top_y: int,
        bot_y: int,
        pos: float,
        now: float,
        pulse: float,
        sab: float,
    ) -> None:
        stage_h = bot_y - top_y
        if stage_h < 100:
            return

        # Зимний заснеженный бульвар Лос-Сантоса
        road_rect = QRectF(16, top_y, W - 32, stage_h - 8)
        road_bg = QLinearGradient(0, top_y, 0, bot_y)
        road_bg.setColorAt(0.0, QColor(15, 21, 42, 220))
        road_bg.setColorAt(0.65, QColor(20, 26, 48, 235))
        road_bg.setColorAt(1.0, QColor(32, 42, 68, 245))
        painter.setPen(QPen(QColor(255, 65, 90) if sab > 0.25 else QColor(50, 75, 130), 2))
        painter.setBrush(QBrush(road_bg))
        painter.drawRoundedRect(road_rect, 14, 14)

        # Заснеженный край дороги снизу
        snow_y = bot_y - 26
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(215, 232, 255, 60))
        painter.drawRect(QRectF(18, snow_y, W - 36, 18))

        # Разделим левую часть (Лоурайдер) и правую (GTA ритм-дорожка)
        car_area_w = min(310, int(W * 0.29))
        self._paint_santa_lowrider(painter, 16, top_y, car_area_w, stage_h - 8, pulse, sab, now)

        # Ритм-дорожка GTA Lowrider
        track_x = 16 + car_area_w + 10
        track_w = W - 16 - track_x - 16
        self._paint_rhythm_highway(painter, track_x, top_y + 12, track_w, stage_h - 32, pos, now, pulse, sab)

    def _paint_santa_lowrider(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        h: int,
        pulse: float,
        sab: float,
        now: float,
    ) -> None:
        self.brawler.paint(
            painter, x0, y0, w, h, pulse, sab, now,
            overdrive=self._is_overdrive(now),
            is_holding=bool(self._active_holds),
        )

    def _paint_rhythm_highway(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        h: int,
        pos: float,
        now: float,
        pulse: float,
        sab: float,
    ) -> None:
        if self._highway_mode == "gta1":
            self._paint_highway_gta1(painter, x0, y0, w, h, pos, now, pulse, sab)
        else:
            self._paint_highway_gh4(painter, x0, y0, w, h, pos, now, pulse, sab)

    def _paint_overdrive_badge(self, painter: QPainter, x0: int, y0: int, w: int, now: float) -> None:
        od_on = self._is_overdrive(now)
        od_ready = self.hype >= 50.0
        od_btn = self.haute42.overdrive_button if (self.haute42 and self.haute42.connected) else None
        key_txt = f"#{od_btn} / Shift" if od_btn is not None else "Shift / Enter"
        badge_w = min(260, max(200, w // 3))
        bx = x0 + w - badge_w - 8
        by = y0 - 2
        if od_on:
            border, bg, fg = QColor(255, 225, 65), QColor(255, 200, 45, 70), QColor(255, 235, 110)
            txt = f"★ OVERDRIVE ×2 ({self._overdrive_until - now:.1f}с)"
        elif od_ready:
            glow_a = int(120 + 80 * math.sin(now * 9.0))
            border, bg, fg = QColor(255, 225, 65, glow_a), QColor(255, 217, 61, 45), QColor(255, 225, 65)
            txt = f"★ OVERDRIVE [{key_txt}]"
        else:
            border, bg, fg = QColor(65, 85, 140), QColor(14, 20, 40, 180), QColor(165, 185, 225)
            txt = f"{self.hype:.0f}%  [{key_txt}]"
        painter.setPen(QPen(border, 1.5))
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(bx, by, badge_w, 19), 6, 6)
        painter.setFont(self._f_hud_smb)
        painter.setPen(fg)
        painter.drawText(QRectF(bx, by, badge_w, 19), Qt.AlignmentFlag.AlignCenter, txt)

    def _paint_roll_zones(
        self,
        painter: QPainter,
        x0: int,
        w: int,
        hit_x: int,
        top_y: float,
        bot_y: float,
        pos: float,
        px_per_sec: float,
        scroll_s: float,
        now: float,
    ) -> None:
        for zs, ze in self.chart.roll_zones:
            if ze < pos - 0.15 or zs > pos + scroll_s + 0.15:
                continue
            zx0 = max(float(x0 + 4), hit_x + (zs - pos) * px_per_sec)
            zx1 = min(float(x0 + w - 8), hit_x + (ze - pos) * px_per_sec)
            if zx1 <= zx0 + 4:
                continue
            a = int(55 + 35 * math.sin(now * 14.0))
            painter.setPen(QPen(QColor(255, 217, 61, 210), 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(255, 217, 61, a))
            painter.drawRoundedRect(QRectF(zx0, top_y, zx1 - zx0, bot_y - top_y), 8, 8)
            painter.setFont(self._f_hud_md)
            painter.setPen(QColor(255, 232, 110))
            painter.drawText(
                QRectF(zx0 + 4, top_y + 2, max(10.0, zx1 - zx0 - 8), 20),
                Qt.AlignmentFlag.AlignCenter,
                "MASH!",
            )

    def _collect_visible_notes(
        self,
        pos: float,
        scroll_s: float,
        hit_x: int,
        px_per_sec: float,
        x_min: float,
        x_max: float,
    ) -> list[tuple[BeatNote, float, float]]:
        out: list[tuple[BeatNote, float, float]] = []
        notes = self.chart.notes
        for idx in range(self._note_cursor, len(notes)):
            n = notes[idx]
            dt_start = n.time - pos
            dt_end = (n.time + n.duration) - pos
            if dt_start > scroll_s + 0.15:
                break
            if dt_end < -0.22:
                continue
            if n.hit_state != "pending" and n.hold_state != "holding":
                continue
            nx = hit_x + dt_start * px_per_sec
            nx_end = hit_x + dt_end * px_per_sec
            if nx_end >= x_min and nx <= x_max:
                out.append((n, nx, nx_end))
        return out

    def _paint_highway_gh4_vertical(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        h: int,
        pos: float,
        now: float,
        pulse: float,
        sab: float,
    ) -> None:
        """Вертикальная 4-дорожечная дорога Guitar Hero (сверху вниз) 1-в-1 под 4 верхние кнопки хитбокса."""
        scroll_s = max(0.7, self.diff.scroll_sec * self._scroll_scale)
        od_on = self._is_overdrive(now)

        # Рамка панели дорожки (плоская заливка без тяжёлого QLinearGradient на каждый кадр)
        panel_rect = QRectF(x0, y0, w, h)
        painter.setPen(QPen(QColor(255, 217, 61) if od_on else QColor(58, 86, 150), 2))
        painter.setBrush(QColor(12, 16, 36, 240))
        painter.drawRoundedRect(panel_rect, 14, 14)

        # Верхняя шапка панели + индикатор 5-й кнопки Overdrive
        painter.setFont(self._f_hud_smb)
        painter.setPen(QColor(175, 200, 245))
        painter.drawText(
            QRectF(x0 + 12, y0 + 8, w * 0.50, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "★ GH 4 ВЕРХНИХ",
        )
        self._paint_overdrive_badge(painter, x0, y0 + 10, w - 10, now)

        # Геометрия 4 вертикальных колонн (сверху вниз -> удар внизу у кнопок!)
        lanes_top = y0 + 36
        pad_area_h = 62
        hit_y = y0 + h - pad_area_h - 14
        travel_h = max(140.0, float(hit_y - lanes_top))
        px_per_sec = travel_h / max(0.4, scroll_s)

        inner_x = x0 + 14
        inner_w = w - 28
        col_gap = 10.0
        col_w = (inner_w - 3 * col_gap) / 4.0
        lane_xs = [inner_x + i * (col_w + col_gap) + col_w * 0.5 for i in range(4)]

        # 4 вертикальных трека
        for li in range(4):
            col = QColor(LANE_COLORS_HEX[li])
            lx = inner_x + li * (col_w + col_gap)
            painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 115 if od_on else 65), 1.3))
            painter.setBrush(QColor(13, 18, 38, 215))
            painter.drawRoundedRect(QRectF(lx, lanes_top, col_w, hit_y - lanes_top + 12), 10, 10)

        # Горизонтальная тактовая сетка и направляющие без AA (быстро и чётко!)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        for li in range(4):
            col = QColor(LANE_COLORS_HEX[li])
            painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 42), 1))
            painter.drawLine(int(lane_xs[li]), int(lanes_top + 6), int(lane_xs[li]), int(hit_y + 6))
        period_s = 60.0 / max(40.0, self.chart.bpm)
        if period_s > 0.2:
            first_b = math.floor(pos / period_s) * period_s
            bt = first_b
            while bt <= pos + scroll_s + 0.05:
                if bt >= pos - 0.02:
                    by = hit_y - (bt - pos) * px_per_sec
                    if lanes_top <= by <= hit_y:
                        is_bar = (int(round(bt / period_s)) % 4 == 0)
                        painter.setPen(QPen(QColor(180, 205, 255, 58 if is_bar else 26), 1.5 if is_bar else 1.0))
                        painter.drawLine(int(inner_x + 4), int(by), int(inner_x + inner_w - 4), int(by))
                bt += period_s
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Горизонтальные золотые Roll-зоны перед дропом («КАЧАЙ ГИДРАВЛИКУ!»)
        for zs, ze in self.chart.roll_zones:
            if ze < pos - 0.15 or zs > pos + scroll_s + 0.15:
                continue
            zy_bot = min(float(hit_y), hit_y - (zs - pos) * px_per_sec)
            zy_top = max(float(lanes_top), hit_y - (ze - pos) * px_per_sec)
            if zy_bot <= zy_top + 6:
                continue
            a = int(55 + 35 * math.sin(now * 14.0))
            painter.setPen(QPen(QColor(255, 217, 61, 210), 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(255, 217, 61, a))
            painter.drawRoundedRect(QRectF(inner_x, zy_top, inner_w, zy_bot - zy_top), 8, 8)
            painter.setFont(self._f_hud_md)
            painter.setPen(QColor(255, 238, 120))
            painter.drawText(
                QRectF(inner_x, zy_top, inner_w, max(20.0, zy_bot - zy_top)),
                Qt.AlignmentFlag.AlignCenter,
                "MASH!",
            )

        # Горизонтальная линия удара (Strike Line)
        strike_col = QColor(255, 65, 90) if sab > 0.25 else (QColor(255, 225, 65) if od_on else QColor(235, 242, 255, 185))
        painter.setPen(QPen(strike_col, 3.0))
        painter.drawLine(QPointF(inner_x - 2, hit_y), QPointF(inner_x + inner_w + 2, hit_y))

        hw_pressed = (
            self.haute42.get_pressed_lanes()
            if (self.haute42 and self.haute42.connected)
            else [False, False, False, False]
        )
        hw_btns = self.haute42.lane_buttons if (self.haute42 and self.haute42.connected) else None
        key_hints = ("Q / ◀", "W / ▼", "E / ▲", "R / ▶")

        # 4 верхних кнопки-приёмника хитбокса внизу дороги
        pad_y = hit_y + 22
        pad_h = 40.0
        for li in range(4):
            col = QColor(LANE_COLORS_HEX[li])
            is_down = hw_pressed[li] or self._kb_pressed[li]
            is_hold = li in self._active_holds
            prox = self._approach_prox[li]
            cx = lane_xs[li]

            # Целевой приёмник с мягкой пульсацией перед прилётом ноты (синхронно с LED хитбокса!)
            rr = max(14.0, min(22.0, col_w * 0.30)) + prox * 4.0 + (pulse * 2.0 if (is_down or is_hold) else 0.0)
            ring_alpha = 195 if is_hold else (120 if is_down else int(28 + prox * 115))
            ring_pen = QColor(255, 240, 140) if (is_hold or prox >= 0.72) else col
            painter.setPen(QPen(ring_pen, 3.2 if (is_down or is_hold or prox >= 0.5) else 2.0))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), ring_alpha))
            painter.drawEllipse(QPointF(cx, hit_y), rr, rr)

            # Кнопка-подсказка в стиле клавиши хитбокса (#4 #5 #6 #7)
            lx = inner_x + li * (col_w + col_gap) + 2
            lbl_rect = QRectF(lx, pad_y, col_w - 4, pad_h)
            pad_alpha = int(32 + prox * 130)
            painter.setPen(QPen(ring_pen, 2.4 if (is_down or is_hold or prox >= 0.5) else 1.2))
            painter.setBrush(col if is_down else QColor(col.red(), col.green(), col.blue(), pad_alpha))
            painter.drawRoundedRect(lbl_rect, 10, 10)
            painter.setFont(self._f_hud_nm if hw_btns else self._f_hud_smb)
            painter.setPen(QColor(10, 14, 24) if is_down else QColor(238, 244, 255))
            tag = f"#{hw_btns[li]}" if hw_btns else key_hints[li]
            painter.drawText(lbl_rect, Qt.AlignmentFlag.AlignCenter, tag)

        # Собираем видимые ноты и хвосты зажатий от _note_cursor
        visible: list[tuple[BeatNote, float, float]] = []
        notes = self.chart.notes
        for idx in range(self._note_cursor, len(notes)):
            n = notes[idx]
            dt_s = n.time - pos
            dt_e = (n.time + n.duration) - pos
            if dt_s > scroll_s + 0.15:
                break
            if dt_e < -0.22:
                continue
            if n.hit_state != "pending" and n.hold_state != "holding":
                continue
            ny = hit_y - dt_s * px_per_sec
            ny_end = hit_y - dt_e * px_per_sec
            if ny_end <= hit_y + 26 and ny >= lanes_top - 22:
                visible.append((n, ny, ny_end))

        # Горизонтальные золотые перемычки (для супер-аккордов 3–4 кнопок — широкая золотая лента!)
        chord_groups: dict[int, list[tuple[BeatNote, float]]] = {}
        for n, ny, _ in visible:
            if n.chord_id != -1 and n.hit_state == "pending":
                chord_groups.setdefault(n.chord_id, []).append((n, ny))
        for grp in chord_groups.values():
            if len(grp) >= 2:
                xs = sorted(lane_xs[gn.lane] for gn, _ in grp)
                gy = grp[0][1]
                if len(grp) >= 3:
                    band_a = int(68 + 26 * math.sin(now * 12.0))
                    painter.setPen(QPen(QColor(255, 224, 90, 210), 1.8))
                    painter.setBrush(QColor(255, 212, 55, band_a))
                    painter.drawRoundedRect(QRectF(xs[0] - 20, gy - 11, (xs[-1] - xs[0]) + 40, 22), 11, 11)
                    painter.setPen(QPen(QColor(255, 232, 110, 240), 7))
                    painter.drawLine(QPointF(xs[0], gy), QPointF(xs[-1], gy))
                else:
                    painter.setPen(QPen(QColor(255, 217, 61, 215), 4))
                    painter.drawLine(QPointF(xs[0], gy), QPointF(xs[-1], gy))

        # Сначала рисуем вертикальные хвосты Hold/Sustain (дышат от пульса бита при удержании!)
        base_tail_w = max(14.0, min(22.0, col_w * 0.28))
        for n, ny, ny_end in visible:
            if n.duration < 0.38:
                continue
            r_col = QColor(LANE_COLORS_HEX[n.lane])
            is_holding = n.hold_state == "holding"
            is_lead = (n.sustain_kind == "lead")
            is_chord_tail = (n.sustain_kind == "chord")
            tail_w = base_tail_w + (pulse * 4.5 if is_holding else 0.0)
            ty_bot = float(hit_y) if is_holding else min(float(hit_y + 18), ny)
            ty_top = max(float(lanes_top + 2), ny_end)
            if ty_bot <= ty_top + 2:
                continue
            cx = lane_xs[n.lane]
            if is_chord_tail:
                glow_a = int(195 + 55 * math.sin(now * 20.0)) if is_holding else 205
                painter.setPen(QPen(QColor(255, 232, 120, glow_a), 3.4 if is_holding else 2.5))
                painter.setBrush(QColor(255, 212, 70, 200 if is_holding else 120))
            elif is_holding:
                glow_a = int(175 + 75 * math.sin(now * 24.0))
                painter.setPen(QPen(QColor(255, 245, 160, glow_a), 2.8))
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 225))
            elif is_lead:
                painter.setPen(QPen(QColor(255, 255, 255, 195), 1.8))
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 165))
            else:
                painter.setPen(QPen(QColor(255, 255, 255, 125), 1.2))
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 130))
            painter.drawRoundedRect(QRectF(cx - tail_w * 0.5, ty_top, tail_w, ty_bot - ty_top), tail_w * 0.5, tail_w * 0.5)

            # Переливающаяся синусоида внутри «lead / иии-хиии» холдов!
            if is_lead and (ty_bot - ty_top) > 16:
                wave = QPainterPath()
                steps = max(6, int((ty_bot - ty_top) / 8))
                for si in range(steps + 1):
                    py = ty_top + (ty_bot - ty_top) * si / steps
                    px = cx + math.sin(py * 0.14 - now * 16.0) * (tail_w * 0.28)
                    if si == 0:
                        wave.moveTo(px, py)
                    else:
                        wave.lineTo(px, py)
                painter.setPen(QPen(QColor(255, 255, 255, 235 if is_holding else 190), 2.2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(wave)

            # Яркий колпачок на конце хвоста
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 230 if is_holding else 165))
            painter.drawEllipse(QPointF(cx, ty_top), 4.5, 4.5)

        # Головы нот (ближние к линии удара — поверх дальних)
        rad = max(14.0, min(22.0, col_w * 0.31))
        for n, ny, _ in reversed(visible):
            if n.hit_state != "pending":
                continue
            if ny < lanes_top - 10 or ny > hit_y + 24:
                continue
            cx = lane_xs[n.lane]
            r_col = QColor(LANE_COLORS_HEX[n.lane])
            if abs(ny - hit_y) < 34:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 100))
                painter.drawEllipse(QPointF(cx, ny), rad + 7, rad + 7)
            ring = QColor(255, 240, 120) if (od_on or n.sustain_kind == "lead") else QColor(255, 255, 255)
            painter.setPen(QPen(ring, 2.8 if (n.is_accent or n.duration >= 0.38) else 1.7))
            painter.setBrush(r_col)
            painter.drawEllipse(QPointF(cx, ny), rad, rad)
            painter.setFont(self._f_hud_nm)
            painter.setPen(QColor(10, 14, 24))
            lbl = "♪" if n.sustain_kind == "lead" else (f"#{hw_btns[n.lane]}" if hw_btns else ("Q", "W", "E", "R")[n.lane])
            painter.drawText(QRectF(cx - rad, ny - rad, rad * 2, rad * 2), Qt.AlignmentFlag.AlignCenter, lbl)

        # Всплывающие оценки попадания над strike-линией
        for pop in self._popups:
            age = (now - pop.created_at) / 0.85
            a = max(0, min(255, int((1.0 - age) * 255)))
            c = QColor(pop.color.red(), pop.color.green(), pop.color.blue(), a)
            painter.setFont(self._f_popup)
            painter.setPen(c)
            py = hit_y - 54 - age * 28 + pop.y_shift
            painter.drawText(
                QRectF(x0 + 8, py, w - 16, 26),
                Qt.AlignmentFlag.AlignCenter,
                pop.text,
            )

    def _paint_highway_gh4(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        h: int,
        pos: float,
        now: float,
        pulse: float,
        sab: float,
    ) -> None:
        """4 параллельные горизонтальные дорожки в стиле Guitar Hero с хвостами-зажатиями."""
        scroll_s = max(0.7, self.diff.scroll_sec * self._scroll_scale)
        hit_x = x0 + 96
        travel_w = max(180, w - 122)
        px_per_sec = travel_w / max(0.4, scroll_s)
        od_on = self._is_overdrive(now)

        # Заголовок режима и индикатор 5-й кнопки Overdrive
        painter.setFont(self._f_hud_smb)
        painter.setPen(QColor(150, 175, 225))
        painter.drawText(QRectF(x0 + 6, y0 - 2, 240, 19), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "★ GUITAR HERO • 4 ДОРОЖКИ")
        self._paint_overdrive_badge(painter, x0, y0, w, now)

        lanes_top = y0 + 21
        lanes_h = max(120, h - 24)
        lane_step = lanes_h / 4.0
        lane_band = max(24.0, lane_step - 5.0)
        lane_ys = [lanes_top + (i + 0.5) * lane_step for i in range(4)]

        hw_pressed = (
            self.haute42.get_pressed_lanes()
            if (self.haute42 and self.haute42.connected)
            else [False, False, False, False]
        )
        hw_btns = self.haute42.lane_buttons if (self.haute42 and self.haute42.connected) else None
        key_hints = ("Q", "W", "E", "R")

        # Фоновые полосы 4 дорожек
        for li in range(4):
            col = QColor(LANE_COLORS_HEX[li])
            ry = lane_ys[li] - lane_band * 0.5
            painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 110 if od_on else 65), 1.2))
            painter.setBrush(QColor(12, 16, 34, 215))
            painter.drawRoundedRect(QRectF(x0, ry, w - 8, lane_band), 10, 10)
            # Центральная тонкая направляющая линия
            painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 40), 1))
            painter.drawLine(QPointF(hit_x + 20, lane_ys[li]), QPointF(x0 + w - 18, lane_ys[li]))

        # Золотая Roll-зона перед дропом
        self._paint_roll_zones(
            painter, x0, w, hit_x, lanes_top, lanes_top + lanes_h - 4, pos, px_per_sec, scroll_s, now
        )

        # Вертикальная линия удара (Strike Line)
        strike_col = QColor(255, 65, 90) if sab > 0.25 else (QColor(255, 225, 65) if od_on else QColor(235, 242, 255, 160))
        painter.setPen(QPen(strike_col, 2.5))
        painter.drawLine(QPointF(hit_x, lanes_top - 2), QPointF(hit_x, lanes_top + lanes_h - 2))

        # Кнопки-приёмники слева (Haute42 # / QWER)
        pad_w = 56
        pad_h = min(lane_band - 4, 38.0)
        for li in range(4):
            col = QColor(LANE_COLORS_HEX[li])
            is_down = hw_pressed[li] or self._kb_pressed[li]
            is_hold = li in self._active_holds
            cy = lane_ys[li]
            # Подпись клавиши слева от линии удара
            lbl_rect = QRectF(x0 + 4, cy - pad_h * 0.42, 58, pad_h * 0.84)
            painter.setPen(QPen(col, 2.0 if (is_down or is_hold) else 1.0))
            painter.setBrush(col if is_down else QColor(col.red(), col.green(), col.blue(), 42))
            painter.drawRoundedRect(lbl_rect, 7, 7)
            painter.setFont(self._f_hud_smb)
            painter.setPen(QColor(10, 14, 24) if is_down else QColor(232, 240, 255))
            tag = f"{LANE_ARROWS[li]} #{hw_btns[li]}" if hw_btns else f"{LANE_ARROWS[li]} {key_hints[li]}"
            painter.drawText(lbl_rect, Qt.AlignmentFlag.AlignCenter, tag)

            # Целевой кружок на strike-линии
            rr = max(13.0, min(19.0, lane_band * 0.39)) + (pulse * 2.5 if (is_down or is_hold) else 0.0)
            painter.setPen(QPen(QColor(255, 235, 110) if is_hold else col, 3.0 if (is_down or is_hold) else 2.0))
            painter.setBrush(
                QColor(col.red(), col.green(), col.blue(), 190 if is_hold else (120 if is_down else 28))
            )
            painter.drawEllipse(QPointF(hit_x, cy), rr, rr)

        # Собираем видимые ноты и хвосты зажатий от _note_cursor
        visible = self._collect_visible_notes(pos, scroll_s, hit_x, px_per_sec, x0 + 18, x0 + w - 16)

        # Соединительные планки для двойных аккордов
        chord_groups: dict[int, list[tuple[BeatNote, float]]] = {}
        for n, nx, _nx_end in visible:
            if n.chord_id != -1 and n.hit_state == "pending":
                chord_groups.setdefault(n.chord_id, []).append((n, nx))
        for grp in chord_groups.values():
            if len(grp) >= 2:
                ys = sorted(lane_ys[gn.lane] for gn, _ in grp)
                gx = grp[0][1]
                if len(grp) >= 3:
                    painter.setPen(QPen(QColor(255, 224, 90, 210), 1.6))
                    painter.setBrush(QColor(255, 212, 55, 72))
                    painter.drawRoundedRect(QRectF(gx - 10, ys[0] - 18, 20, (ys[-1] - ys[0]) + 36), 10, 10)
                    painter.setPen(QPen(QColor(255, 232, 110, 240), 7))
                else:
                    painter.setPen(QPen(QColor(255, 217, 61, 210), 4))
                painter.drawLine(QPointF(gx, ys[0]), QPointF(gx, ys[-1]))

        # Сначала рисуем неоновые хвосты Hold / Sustain (дышат от пульса при удержании!)
        base_tail_h = max(10.0, min(16.0, lane_band * 0.32))
        for n, nx, nx_end in visible:
            if n.duration < 0.38:
                continue
            r_col = QColor(LANE_COLORS_HEX[n.lane])
            is_holding = n.hold_state == "holding"
            is_chord_tail = (n.sustain_kind == "chord")
            tail_h = base_tail_h + (pulse * 4.0 if is_holding else 0.0)
            tx0 = float(hit_x) if is_holding else max(float(x0 + 62), nx)
            tx1 = min(float(x0 + w - 12), nx_end)
            if tx1 <= tx0 + 2:
                continue
            ty = lane_ys[n.lane] - tail_h * 0.5
            if is_chord_tail:
                painter.setPen(QPen(QColor(255, 232, 120, 225 if is_holding else 195), 3.0 if is_holding else 2.2))
                painter.setBrush(QColor(255, 212, 70, 195 if is_holding else 115))
            elif is_holding:
                glow_a = int(170 + 70 * math.sin(now * 24.0))
                painter.setPen(QPen(QColor(255, 240, 140, glow_a), 2.5))
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 220))
            else:
                painter.setPen(QPen(QColor(255, 255, 255, 130), 1.2))
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 135))
            painter.drawRoundedRect(QRectF(tx0, ty, tx1 - tx0, tail_h), tail_h * 0.5, tail_h * 0.5)
            # Яркий наконечник хвоста
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 220 if is_holding else 155))
            painter.drawEllipse(QPointF(tx1, lane_ys[n.lane]), 4.0, 4.0)

        # Затем головы нот (справа налево)
        rad = max(13.0, min(19.0, lane_band * 0.40))
        for n, nx, _nx_end in reversed(visible):
            if n.hit_state != "pending":
                continue
            if nx < x0 + 50 or nx > x0 + w - 14:
                continue
            ny = lane_ys[n.lane]
            r_col = QColor(LANE_COLORS_HEX[n.lane])
            if abs(nx - hit_x) < 34:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 95))
                painter.drawEllipse(QPointF(nx, ny), rad + 7, rad + 7)
            painter.setPen(QPen(QColor(255, 225, 65) if (od_on or n.duration >= 0.38) else QColor(255, 255, 255), 2.5 if n.is_accent else 1.6))
            painter.setBrush(r_col)
            painter.drawEllipse(QPointF(nx, ny), rad, rad)
            painter.setFont(self._f_arrow_sm)
            painter.setPen(QColor(10, 14, 24))
            painter.drawText(QRectF(nx - rad, ny - rad, rad * 2, rad * 2), Qt.AlignmentFlag.AlignCenter, LANE_ARROWS[n.lane])

        # Всплывающие оценки попадания
        for pop in self._popups:
            age = (now - pop.created_at) / 0.85
            a = max(0, min(255, int((1.0 - age) * 255)))
            c = QColor(pop.color.red(), pop.color.green(), pop.color.blue(), a)
            painter.setFont(self._f_popup)
            painter.setPen(c)
            py = lanes_top + 10 - age * 26 + pop.y_shift
            painter.drawText(
                QRectF(hit_x + 28 + pop.x_offset, py, 420, 26),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                pop.text,
            )

    def _paint_highway_gta1(
        self,
        painter: QPainter,
        x0: int,
        y0: int,
        w: int,
        h: int,
        pos: float,
        now: float,
        pulse: float,
        sab: float,
    ) -> None:
        """Классическая 1-полосная труба GTA Lowrider (с поддержкой Hold-хвостов и Roll-зон)."""
        hit_x = x0 + 82
        lane_cy = y0 + int(h * 0.45)
        scroll_s = max(0.7, self.diff.scroll_sec * self._scroll_scale)
        travel_w = max(180, w - 110)
        px_per_sec = travel_w / max(0.4, scroll_s)

        painter.setFont(self._f_hud_smb)
        painter.setPen(QColor(150, 175, 225))
        painter.drawText(QRectF(x0 + 6, y0 - 2, 240, 19), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "★ GTA LOWRIDER • 1 ПОЛОСА")
        self._paint_overdrive_badge(painter, x0, y0, w, now)

        # Дорожка (трек GTA SA)
        lane_rect = QRectF(x0, lane_cy - 34, w - 8, 68)
        painter.setPen(QPen(QColor(70, 95, 165, 160), 1.5))
        painter.setBrush(QColor(10, 14, 30, 200))
        painter.drawRoundedRect(lane_rect, 34, 34)

        # Roll-зона перед дропом
        self._paint_roll_zones(painter, x0, w, hit_x, lane_cy - 34, lane_cy + 34, pos, px_per_sec, scroll_s, now)

        # Целевое кольцо удара
        ring_r = 30 + pulse * 4.0
        ring_col = QColor(255, 65, 90) if sab > 0.25 else QColor(255, 217, 61)
        painter.setPen(QPen(ring_col, 4))
        painter.setBrush(QColor(255, 217, 61, int(25 + pulse * 40)))
        painter.drawEllipse(QPointF(hit_x, lane_cy), ring_r, ring_r)
        painter.setPen(QPen(QColor(255, 255, 255, 110), 1.5, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(hit_x, lane_cy), 22, 22)

        visible = self._collect_visible_notes(pos, scroll_s, hit_x, px_per_sec, x0 + 18, x0 + w - 22)
        chord_groups: dict[int, list[tuple[BeatNote, float]]] = {}
        for n, nx, _ in visible:
            if n.chord_id != -1 and n.hit_state == "pending":
                chord_groups.setdefault(n.chord_id, []).append((n, nx))
        for grp in chord_groups.values():
            if len(grp) >= 2:
                gx = grp[0][1]
                if len(grp) >= 3:
                    painter.setPen(QPen(QColor(255, 232, 110, 235), 7))
                    painter.drawLine(QPointF(gx, lane_cy - 26), QPointF(gx, lane_cy + 26))
                else:
                    painter.setPen(QPen(QColor(255, 217, 61, 210), 4))
                    painter.drawLine(QPointF(gx, lane_cy - 18), QPointF(gx, lane_cy + 18))

        # Хвосты зажатий
        for n, nx, nx_end in visible:
            if n.duration < 0.38:
                continue
            r_col = QColor(LANE_COLORS_HEX[n.lane])
            is_holding = n.hold_state == "holding"
            tx0 = float(hit_x) if is_holding else max(float(x0 + 24), nx)
            tx1 = min(float(x0 + w - 16), nx_end)
            if tx1 > tx0 + 2:
                painter.setPen(QPen(QColor(255, 235, 120) if is_holding else QColor(255, 255, 255, 120), 1.5))
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 200 if is_holding else 110))
                painter.drawRoundedRect(QRectF(tx0, lane_cy - 7, tx1 - tx0, 14), 7, 7)

        for note, nx, _ in reversed(visible):
            if note.hit_state != "pending":
                continue
            if nx < x0 + 18 or nx > x0 + w - 22:
                continue
            ny = lane_cy
            if note.chord_id != -1:
                grp = chord_groups.get(note.chord_id, [])
                if len(grp) >= 2:
                    idx_in_g = next((i for i, (gn, _) in enumerate(grp) if gn.id == note.id), 0)
                    span = 34.0 if len(grp) == 2 else 48.0
                    ny = lane_cy - span * 0.5 + span * idx_in_g / (len(grp) - 1)
            r_col = QColor(LANE_COLORS_HEX[note.lane])
            rad = 22 if note.chord_id == -1 else 16
            if abs(nx - hit_x) < 36:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(r_col.red(), r_col.green(), r_col.blue(), 90))
                painter.drawEllipse(QPointF(nx, ny), rad + 9, rad + 9)
            painter.setPen(QPen(QColor(255, 255, 255), 2.5 if note.is_accent else 1.5))
            painter.setBrush(r_col)
            painter.drawEllipse(QPointF(nx, ny), rad, rad)
            painter.setFont(self._f_arrow_lg if note.chord_id == -1 else self._f_arrow_sm)
            painter.setPen(QColor(10, 14, 24))
            painter.drawText(QRectF(nx - rad, ny - rad, rad * 2, rad * 2), Qt.AlignmentFlag.AlignCenter, LANE_ARROWS[note.lane])

        hw_pressed = (
            self.haute42.get_pressed_lanes()
            if (self.haute42 and self.haute42.connected)
            else [False, False, False, False]
        )
        pad_y = lane_cy + 44
        pad_w, pad_h, pad_gap = 66, 34, 12
        pads_x0 = hit_x - 24
        key_hints = ("Q / ◀", "W / ▼", "E / ▲", "R / ▶")
        hw_btns = self.haute42.lane_buttons if (self.haute42 and self.haute42.connected) else None
        for lane_idx in range(4):
            px = pads_x0 + lane_idx * (pad_w + pad_gap)
            if px + pad_w > x0 + w:
                break
            is_down = hw_pressed[lane_idx] or self._kb_pressed[lane_idx]
            col = QColor(LANE_COLORS_HEX[lane_idx])
            painter.setPen(QPen(col, 2.5 if is_down else 1.3))
            painter.setBrush(col if is_down else QColor(col.red(), col.green(), col.blue(), 35))
            painter.drawRoundedRect(QRectF(px, pad_y, pad_w, pad_h), 8, 8)
            painter.setFont(self._f_hud_md if hw_btns else self._f_hud_nm)
            painter.setPen(QColor(10, 14, 24) if is_down else QColor(230, 238, 255))
            label = f"{key_hints[lane_idx]}" if not hw_btns else f"{LANE_ARROWS[lane_idx]} #{hw_btns[lane_idx]}"
            painter.drawText(QRectF(px, pad_y, pad_w, pad_h), Qt.AlignmentFlag.AlignCenter, label)

        for pop in self._popups:
            age = (now - pop.created_at) / 0.85
            a = max(0, min(255, int((1.0 - age) * 255)))
            c = QColor(pop.color.red(), pop.color.green(), pop.color.blue(), a)
            painter.setFont(self._f_popup)
            painter.setPen(c)
            py = lane_cy - 56 - age * 30 + pop.y_shift
            painter.drawText(
                QRectF(hit_x - 36 + pop.x_offset, py, 420, 26),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                pop.text,
            )
