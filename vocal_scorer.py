"""
vocal_scorer.py — Оценка рэп-вокала в реальном времени для Игрока 1:
- Детектор живого голоса (Silero VAD ONNX из faster_whisper / WebRTC VAD) + фильтр фона колонок
- Анализ слогового флоу и ритмических атак (50 Гц speech-band с компенсацией задержки ±140 мс)
- Лёгкая асинхронная сверка реальных слов через faster-whisper tiny + фонетику jellyfish
- Мгновенное начисление поинтов и комбо за каждую дочитанную фразу без фризов UI
"""

from __future__ import annotations

import re
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt

try:
    import sounddevice as sd
    AUDIO_OK = True
except Exception:
    sd = None
    AUDIO_OK = False

try:
    import soundfile as sf
except Exception:
    sf = None


_CYR_LAT_MAP = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ь": "", "ъ": "", "ы": "y", "э": "e", "ю": "yu", "я": "ya",
})


def _norm_token(tok: str) -> str:
    return re.sub(r"[^0-9a-zа-яё]+", "", (tok or "").lower())


def _speech_band_filter(audio: np.ndarray, sr: int) -> np.ndarray:
    """Выделяет речевую полосу 250–3800 Гц, подавляя саб-бас бита и свист."""
    if len(audio) < 32:
        return audio.astype(np.float32, copy=False)
    hi = min(3800.0, sr * 0.45)
    lo = min(250.0, hi * 0.4)
    sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio.astype(np.float32, copy=False)).astype(np.float32)


def _envelope_with_onsets(mono: np.ndarray, sr: int, env_sr: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Строит RMS-огибающую и огибающую слоговых атак на частоте env_sr (по умолч. 50 Гц)."""
    hop = max(1, sr // env_sr)
    n_f = len(mono) // hop
    if n_f <= 1:
        z = np.zeros(max(1, n_f), dtype=np.float32)
        return z, z
    frames = mono[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1)).astype(np.float32)
    onset = np.maximum(0.0, rms - 0.72 * np.roll(rms, 1)).astype(np.float32)
    onset[0] = 0.0
    return rms, onset


def _lag_tolerant_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 7) -> float:
    """Максимальная косинус-похожесть / корреляция двух кривых в окне сдвигов ±max_lag."""
    n = min(len(a), len(b))
    if n < 8:
        return 0.0
    a = a[-n:].astype(np.float32, copy=False)
    b = b[-n:].astype(np.float32, copy=False)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0

    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            aa, bb = a[-lag:], b[: n + lag]
        elif lag > 0:
            aa, bb = a[: n - lag], b[lag:]
        else:
            aa, bb = a, b
        if len(aa) < 6:
            continue
        da = aa - float(np.mean(aa))
        db = bb - float(np.mean(bb))
        denom = float(np.linalg.norm(da) * np.linalg.norm(db))
        if denom > 1e-6:
            c = float(np.dot(da, db)) / denom
            if c > best:
                best = c
        # Для разреженных слоговых атак также учитываем нормированное скалярное произведение
        raw_denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
        if raw_denom > 1e-6:
            c_raw = float(np.dot(aa, bb)) / raw_denom
            if c_raw * 0.88 > best:
                best = c_raw * 0.88
    return max(0.0, min(1.0, best))


def has_working_mic() -> bool:
    """Проверяет, есть ли в системе доступное входное аудио-устройство."""
    if not AUDIO_OK or sd is None:
        return False
    try:
        devs = sd.query_devices()
        return any(int(d.get("max_input_channels", 0)) > 0 for d in devs)
    except Exception:
        return False


class MicEngine:
    """Захват микрофона на 16 кГц (родная частота для Silero VAD и Faster-Whisper) с 50 Гц блоками."""

    SR = 16000
    BLOCK = 320  # 20 мс -> ровно 50 Гц

    def __init__(self):
        self._buf = deque(maxlen=self.SR * 6)
        self._rms_buf = deque(maxlen=400)
        self._stream = None
        self.active = False
        self._lock = threading.Lock()

    def _cb(self, indata, frames, ti, st):
        mono = indata[:, 0] if indata.ndim > 1 else indata.ravel()
        rms = float(np.sqrt(np.mean(mono ** 2)))
        with self._lock:
            self._buf.extend(mono.tolist())
            self._rms_buf.append(rms)

    def start(self) -> bool:
        if not AUDIO_OK or sd is None or self.active:
            return self.active
        try:
            self._stream = sd.InputStream(
                samplerate=self.SR,
                channels=1,
                dtype="float32",
                blocksize=self.BLOCK,
                callback=self._cb,
            )
            self._stream.start()
            self.active = True
            return True
        except Exception as e:
            print(f"Mic error: {e}")
            self.active = False
            return False

    def stop(self) -> None:
        if self._stream:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.active = False

    def waveform(self, n: int = 180) -> np.ndarray:
        with self._lock:
            data = np.array(list(self._buf)[-n * 12 :], dtype=np.float32)
        if len(data) < 10:
            return np.zeros(n, dtype=np.float32)
        step = max(1, len(data) // n)
        return data[::step][:n]

    def rms_window(self, n: int = 75) -> np.ndarray:
        with self._lock:
            d = list(self._rms_buf)[-n:]
        return np.array(d, dtype=np.float32) if d else np.zeros(n, dtype=np.float32)

    def audio_window(self, sec: float = 2.4) -> np.ndarray:
        want = max(320, int(round(sec * self.SR)))
        with self._lock:
            arr = np.array(list(self._buf)[-want:], dtype=np.float32)
        return arr


class _VoiceActivityDetector:
    """Нейросетевой Silero VAD (из faster_whisper) с мгновенным фолбэком на WebRTC VAD."""

    def __init__(self):
        self._silero = None
        self._webrtc = None
        self._init_done = False

    def _ensure_init(self) -> None:
        if self._init_done:
            return
        self._init_done = True
        try:
            from faster_whisper.vad import get_vad_model
            self._silero = get_vad_model()
        except Exception:
            self._silero = None
        if self._silero is None:
            try:
                import webrtcvad
                self._webrtc = webrtcvad.Vad(2)
            except Exception:
                self._webrtc = None

    def speech_prob(self, audio_16k: np.ndarray) -> float:
        """Возвращает вероятность живой речи [0..1] на последних ~0.6–1.0с аудио 16 кГц."""
        if len(audio_16k) < 1024:
            return 0.0
        self._ensure_init()
        seg = audio_16k[-16384:].astype(np.float32, copy=False)

        if self._silero is not None:
            n_usable = (len(seg) // 512) * 512
            if n_usable >= 512:
                try:
                    probs = self._silero(seg[-n_usable:])
                    # Берём максимум/верхний квантиль по чанкам 32 мс — короткие слоги рэпа не гасятся тишиной
                    p_arr = np.asarray(probs, dtype=np.float32).ravel()
                    if len(p_arr):
                        return float(np.percentile(p_arr, 80))
                except Exception:
                    pass

        if self._webrtc is not None:
            pcm = np.clip(seg * 32767.0, -32768, 32767).astype(np.int16)
            step = 320  # 20 ms
            hits = 0
            tot = 0
            for i in range(0, len(pcm) - step + 1, step):
                tot += 1
                try:
                    if self._webrtc.is_speech(pcm[i : i + step].tobytes(), 16000):
                        hits += 1
                except Exception:
                    pass
            if tot > 0:
                return float(hits / tot)

        # Спектрально-модуляционный фолбэк (если ни один VAD не доступен)
        sb = _speech_band_filter(seg, 16000)
        sb_rms = float(np.sqrt(np.mean(sb ** 2)))
        return min(1.0, sb_rms / 0.03)


class _AsyncWordVerifier:
    """
    Фоновая лёгкая сверка произнесённых слов с субтитрами:
    faster-whisper tiny (int8) + нечёткая фонетика jellyfish.
    Никогда не блокирует UI и audio callback.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._lock = threading.Lock()
        self._pending: Optional[tuple[np.ndarray, list[str], str]] = None
        self._event = threading.Event()
        self._stop = False
        self._model = None
        self._model_failed = False
        self._thread: Optional[threading.Thread] = None

        self.last_ratio: float = -1.0  # -1 = ещё не было проверки
        self.last_heard: str = ""
        self.hits: int = 0
        self.total: int = 0

    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._stop = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        self._event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.35)
        self._thread = None

    def submit(self, audio_16k: np.ndarray, expected_words: list[str], lang: str = "ru") -> None:
        if not self.enabled or not expected_words or len(audio_16k) < 12000:
            return
        if self._thread is None:
            self.start()
        with self._lock:
            self._pending = (audio_16k.copy(), list(expected_words), lang)
        self._event.set()

    def _worker(self) -> None:
        try:
            import jellyfish
        except Exception:
            jellyfish = None

        while not self._stop:
            self._event.wait(timeout=0.5)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue

            audio, target_raw, lang = job
            if self._model is None and not self._model_failed:
                try:
                    import rap_karaoke as _rk
                    fw_key = ("fw", "tiny", "cpu", "int8")
                    mdl = _rk._WHISPER_MODELS.get(fw_key)
                    if mdl is None:
                        from faster_whisper import WhisperModel
                        mdl = WhisperModel("tiny", device="cpu", compute_type="int8")
                        _rk._WHISPER_MODELS[fw_key] = mdl
                    self._model = mdl
                except Exception:
                    try:
                        from faster_whisper import WhisperModel
                        self._model = WhisperModel("tiny", device="cpu", compute_type="int8")
                    except Exception:
                        self._model_failed = True
                        continue
            if self._model is None:
                continue

            try:
                pk = float(np.max(np.abs(audio)))
                if pk > 1e-4:
                    audio = audio * min(4.0, 0.7 / pk)
                segs, _ = self._model.transcribe(
                    audio,
                    language=None if lang == "auto" else lang,
                    beam_size=1,
                    vad_filter=False,
                    without_timestamps=True,
                )
                heard_str = " ".join(s.text.strip() for s in segs if s.text).strip()
            except Exception:
                continue

            heard_tokens = [_norm_token(t) for t in heard_str.split() if _norm_token(t)]
            target_tokens = [_norm_token(t) for t in target_raw if _norm_token(t)]
            if not target_tokens:
                continue

            matched = 0
            for tgt in target_tokens:
                tgt_lat = tgt.translate(_CYR_LAT_MAP)
                found = False
                for hrd in heard_tokens:
                    if tgt == hrd or (len(tgt) >= 4 and len(hrd) >= 4 and (tgt[:4] == hrd[:4])):
                        found = True
                        break
                    if jellyfish is not None:
                        sim = jellyfish.jaro_winkler_similarity(tgt_lat, hrd.translate(_CYR_LAT_MAP))
                        if sim >= 0.74:
                            found = True
                            break
                if found:
                    matched += 1

            ratio = matched / max(1, len(target_tokens))
            with self._lock:
                self.last_ratio = ratio
                self.last_heard = heard_str[:38]
                self.hits += matched
                self.total += len(target_tokens)


class RapScorer:
    """
    Оценка рэп-вокала Игрока 1:
    - Silero VAD + фильтр шума и звука из колонок (без ложных срабатываний на бит)
    - Слоговый флоу на частоте 50 Гц с допуском задержки ±140 мс
    - Лёгкая фоновая сверка слов (faster-whisper + jellyfish)
    - Живое начисление поинтов (live_points) каждые ~2 сек за прочитанные фразы
    """

    ENV_SR = 50
    MIC_THRES = 0.0075

    def __init__(self, enable_asr: bool = True):
        self.vocal_env: Optional[np.ndarray] = None
        self.vocal_onset: Optional[np.ndarray] = None
        self._rhythm_scores: list[float] = []
        self._coverage_scores: list[float] = []
        self._word_hits = 0
        self._word_total = 0
        self._words: list[dict] = []
        self._lang: str = "ru"

        self._vad = _VoiceActivityDetector()
        self._asr = _AsyncWordVerifier(enabled=enable_asr)

        self._noise_floor = 0.004
        self.vad_active: bool = False
        self.vad_prob: float = 0.0
        self._last_asr_ts: float = -10.0

        # Живые поинты за фразы/такты
        self.live_points: int = 0
        self.p1_combo: int = 0
        self.p1_max_combo: int = 0
        self._bar_scores: list[float] = []
        self._bar_speech_ticks: int = 0
        self._bar_total_ticks: int = 0
        self._bar_start_ts: float = 0.0
        self._pending_awards: deque[tuple[str, tuple[int, int, int]]] = deque(maxlen=16)

    def load_vocal_array(
        self,
        samples: np.ndarray,
        sr: int,
        track_hash: str = "",
        cache_dir: Optional[Path] = None,
    ) -> None:
        """Строит/кэширует огибающую вокала прямо из уже загруженного массива памяти (без чтения WAV с диска)."""
        cfile: Optional[Path] = None
        if cache_dir is not None and track_hash:
            cfile = cache_dir / f"{track_hash}_vocal_env_50.npz"
            if cfile.exists():
                try:
                    z = np.load(str(cfile), allow_pickle=False)
                    self.vocal_env = z["vocal_env"].astype(np.float32)
                    self.vocal_onset = z["vocal_onset"].astype(np.float32)
                    return
                except Exception:
                    pass
        try:
            data = np.asarray(samples, dtype=np.float32)
            if data.ndim > 1:
                data = data.mean(axis=1)
            sb = _speech_band_filter(data, int(sr))
            rms, onset = _envelope_with_onsets(sb, int(sr), env_sr=self.ENV_SR)
            mx_r = float(np.percentile(rms, 99.5)) if len(rms) else 1.0
            mx_o = float(np.percentile(onset, 99.5)) if len(onset) else 1.0
            self.vocal_env = np.clip(rms / max(mx_r, 1e-6), 0.0, 1.5).astype(np.float32)
            self.vocal_onset = np.clip(onset / max(mx_o, 1e-6), 0.0, 1.5).astype(np.float32)
            if cfile is not None:
                cfile.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(str(cfile), vocal_env=self.vocal_env, vocal_onset=self.vocal_onset)
        except Exception as e:
            print(f"RapScorer load error: {e}")
            self.vocal_env = None
            self.vocal_onset = None

    def load_vocal(self, path: Path, track_hash: str = "", cache_dir: Optional[Path] = None) -> None:
        if cache_dir is not None and track_hash:
            cfile = cache_dir / f"{track_hash}_vocal_env_50.npz"
            if cfile.exists():
                try:
                    z = np.load(str(cfile), allow_pickle=False)
                    self.vocal_env = z["vocal_env"].astype(np.float32)
                    self.vocal_onset = z["vocal_onset"].astype(np.float32)
                    return
                except Exception:
                    pass
        if sf is None:
            self.vocal_env = None
            self.vocal_onset = None
            return
        try:
            data, sr = sf.read(str(path), dtype="float32")
            self.load_vocal_array(data, int(sr), track_hash=track_hash, cache_dir=cache_dir)
        except Exception as e:
            print(f"RapScorer load error: {e}")
            self.vocal_env = None
            self.vocal_onset = None

    def set_words(self, words: list[dict], lang: str = "ru") -> None:
        self._words = words or []
        self._lang = lang or "ru"

    def set_asr_enabled(self, enabled: bool) -> None:
        self._asr.enabled = bool(enabled)
        if not enabled:
            self._asr.stop()

    def stop(self) -> None:
        self._asr.stop()

    def consume_awards(self) -> list[tuple[str, tuple[int, int, int]]]:
        """Возвращает новые события начисления поинтов Игрока 1 для всплывающих поп-апов."""
        out: list[tuple[str, tuple[int, int, int]]] = []
        while self._pending_awards:
            out.append(self._pending_awards.popleft())
        return out

    def score_audio(
        self,
        mic_audio_16k: np.ndarray,
        pos: float,
        playback_rms: float = 0.0,
    ) -> tuple[float, float]:
        """
        Основной вызов с 16 кГц буфера микрофона (~1.8–2.4 с).
        Возвращает (flow_pct, speech_cov_pct).
        """
        if len(mic_audio_16k) < 1600:
            self.vad_active = False
            self.vad_prob = 0.0
            return 0.0, 0.0

        sb = _speech_band_filter(mic_audio_16k, MicEngine.SR)
        m_env, m_onset = _envelope_with_onsets(sb, MicEngine.SR, env_sr=self.ENV_SR)

        # Обновляем адаптивный шумовой порог по тихим кадрам
        if len(m_env) >= 10:
            low_p = float(np.percentile(m_env, 20))
            self._noise_floor = 0.88 * self._noise_floor + 0.12 * min(0.035, max(0.002, low_p))

        recent_rms = float(np.mean(m_env[-min(len(m_env), 25) :]))  # последние 0.5с
        bleed_gate = max(self._noise_floor * 1.75, self.MIC_THRES, float(playback_rms) * 0.13)
        self.vad_prob = self._vad.speech_prob(mic_audio_16k)
        is_speaking = (recent_rms > bleed_gate) and (
            self.vad_prob >= 0.34 or recent_rms > bleed_gate * 1.9
        )
        self.vad_active = bool(is_speaking)

        # Оцениваем флоу / слоговые атаки по совпадающему 50 Гц окну
        flow = 0.0
        win_sec = min(1.8, len(m_env) / self.ENV_SR)
        if self.vocal_env is not None and self.vocal_onset is not None and win_sec >= 0.4:
            hi_idx = min(len(self.vocal_env), max(1, int(round(pos * self.ENV_SR))))
            n_frames = min(len(m_env), int(round(win_sec * self.ENV_SR)), hi_idx)
            lo_idx = max(0, hi_idx - n_frames)
            ref_env = self.vocal_env[lo_idx:hi_idx]
            ref_on = self.vocal_onset[lo_idx:hi_idx]
            mic_env_seg = m_env[-len(ref_env) :]
            mic_on_seg = m_onset[-len(ref_on) :]

            ref_active = float(np.max(ref_env)) > 0.08 if len(ref_env) else False
            if is_speaking and ref_active:
                c_env = _lag_tolerant_corr(mic_env_seg, ref_env, max_lag=7)
                c_on = _lag_tolerant_corr(mic_on_seg, ref_on, max_lag=7)
                # Если человек реально читает по слогам поверх активного куплета, базовый живой зачёт от 45%
                syll_dyn = min(1.0, float(np.std(mic_env_seg) / (np.mean(mic_env_seg) + 1e-6)) * 0.9)
                raw_flow = 0.38 * c_on + 0.34 * c_env + 0.28 * syll_dyn
                flow = min(100.0, 42.0 + 58.0 * raw_flow)
            elif is_speaking:
                # Фристайл/эд-либы в паузе — не обнуляем жёстко, ценим ритмичную дикцию
                syll_dyn = min(1.0, float(np.std(mic_env_seg) / (np.mean(mic_env_seg) + 1e-6)) * 0.85)
                flow = 35.0 + 45.0 * syll_dyn
        elif is_speaking:
            syll_dyn = min(1.0, float(np.std(m_env) / (np.mean(m_env) + 1e-6)) * 0.85)
            flow = 45.0 + 50.0 * syll_dyn

        self._rhythm_scores.append(flow)

        # Покрытие активных слов (Silero VAD + энергетический фильтр)
        cov = self.coverage_avg
        window_words = [w for w in self._words if w["start"] - 0.15 <= pos <= w.get("end", w["start"] + 0.25) + 0.15]
        if window_words:
            self._word_total += len(window_words)
            if is_speaking:
                self._word_hits += len(window_words)
            cov = (self._word_hits / max(1, self._word_total)) * 100.0
        elif self._word_total == 0:
            cov = 65.0 if is_speaking else 0.0
        self._coverage_scores.append(cov)

        # Фоновая лёгкая сверка слов (раз в ~2.3 с, только пока Игрок 1 говорит и в строке >=2 слов)
        if is_speaking and self._asr.enabled and (pos - self._last_asr_ts) >= 2.2:
            phrase_words = [
                str(w.get("word", ""))
                for w in self._words
                if (pos - 2.6) <= float(w.get("end", w["start"])) and float(w.get("start", 0.0)) <= (pos + 0.25)
            ]
            if len(phrase_words) >= 2:
                self._last_asr_ts = pos
                self._asr.submit(mic_audio_16k, phrase_words, self._lang)

        # Начисляем живые поинты за фразу каждые ~2.0 с
        self._bar_total_ticks += 1
        if is_speaking:
            self._bar_speech_ticks += 1
            self._bar_scores.append(flow)
        if self._bar_start_ts <= 0.0:
            self._bar_start_ts = pos
        if (pos - self._bar_start_ts) >= 2.0 or (pos < self._bar_start_ts):
            self._flush_bar(pos, window_words_seen=bool(window_words or (pos > 3.0)))

        return flow, cov

    def _flush_bar(self, pos: float, window_words_seen: bool) -> None:
        self._bar_start_ts = pos
        if self._bar_total_ticks <= 0:
            return
        speech_ratio = self._bar_speech_ticks / max(1, self._bar_total_ticks)
        avg_bar_flow = float(np.mean(self._bar_scores)) if self._bar_scores else 0.0
        self._bar_speech_ticks = 0
        self._bar_total_ticks = 0
        self._bar_scores.clear()

        if speech_ratio >= 0.30 and avg_bar_flow >= 32.0:
            self.p1_combo += 1
            self.p1_max_combo = max(self.p1_max_combo, self.p1_combo)
            mult = min(3, 1 + self.p1_combo // 4)
            word_bonus = 1.0
            has_text_hit = False
            if self._asr.last_ratio >= 0.45:
                word_bonus = 1.25
                has_text_hit = True
            pts = int(round((55 + avg_bar_flow * 0.9) * mult * word_bonus))
            self.live_points += pts
            if has_text_hit:
                self._pending_awards.append((f"★ ТЕКСТ + ФЛОУ! +{pts}", (76, 232, 255)))
            elif avg_bar_flow >= 70.0:
                self._pending_awards.append((f"♪ ЧЁТКИЙ ФЛОУ! +{pts}", (110, 245, 195)))
            else:
                self._pending_awards.append((f"✦ РЭП +{pts}", (160, 215, 255)))
        elif window_words_seen and speech_ratio < 0.12:
            self.p1_combo = 0

    def score_tick(
        self,
        mic_rms_window: np.ndarray,
        pos: float,
        mic_audio_16k: Optional[np.ndarray] = None,
        playback_rms: float = 0.0,
    ) -> tuple[float, float]:
        """Обратная совместимость: при передаче 16 кГц аудио использует полный Silero VAD + флоу."""
        if mic_audio_16k is not None and len(mic_audio_16k) >= 1600:
            return self.score_audio(mic_audio_16k, pos, playback_rms=playback_rms)

        # Фолбэк для прямого вызова с RMS-окном (и в тестах): пересемплируем к 50 Гц и считаем корреляцию
        rhythm = 0.0
        is_speaking = float(np.mean(mic_rms_window[-min(len(mic_rms_window), 15) :])) > self.MIC_THRES if len(mic_rms_window) else False
        self.vad_active = is_speaking
        if self.vocal_env is not None and len(mic_rms_window) >= 6 and is_speaking:
            n_m = len(mic_rms_window)
            hi_idx = min(len(self.vocal_env), max(1, int(round(pos * self.ENV_SR))))
            lo_idx = max(0, hi_idx - n_m)
            v = self.vocal_env[lo_idx:hi_idx]
            if len(v) >= 6:
                c = _lag_tolerant_corr(mic_rms_window[-len(v) :], v, max_lag=5)
                rhythm = 40.0 + 60.0 * c
        self._rhythm_scores.append(rhythm)

        cov = 0.0
        if self._words:
            window_words = [w for w in self._words if w["start"] <= pos <= w.get("end", pos + 0.1)]
            if window_words:
                self._word_total += len(window_words)
                if is_speaking:
                    self._word_hits += len(window_words)
            cov = (self._word_hits / max(1, self._word_total)) * 100.0
        self._coverage_scores.append(cov)
        return rhythm, cov

    @property
    def word_verify_avg(self) -> float:
        if self._asr.total <= 0:
            return -1.0
        return round((self._asr.hits / self._asr.total) * 100.0, 1)

    @property
    def heard_preview(self) -> str:
        return self._asr.last_heard

    @property
    def session(self) -> float:
        r = float(np.mean(self._rhythm_scores)) if self._rhythm_scores else 0.0
        c = float(np.mean(self._coverage_scores)) if self._coverage_scores else 0.0
        wv = self.word_verify_avg
        if wv >= 0.0:
            return min(100.0, r * 0.52 + c * 0.28 + min(100.0, wv * 1.15) * 0.20)
        return min(100.0, r * 0.62 + c * 0.38)

    @property
    def rhythm_avg(self) -> float:
        return float(np.mean(self._rhythm_scores)) if self._rhythm_scores else 0.0

    @property
    def coverage_avg(self) -> float:
        return float(np.mean(self._coverage_scores)) if self._coverage_scores else 0.0

    @property
    def total_p1_points(self) -> int:
        """Общие живые/итоговые очки Игрока 1: живые бары + бонус качества сессии."""
        quality_bonus = int(round(self.session * 25))
        return int(self.live_points + quality_bonus)

    def reset(self) -> None:
        self._rhythm_scores.clear()
        self._coverage_scores.clear()
        self._word_hits = 0
        self._word_total = 0
        self.live_points = 0
        self.p1_combo = 0
        self.p1_max_combo = 0
        self._bar_scores.clear()
        self._bar_speech_ticks = 0
        self._bar_total_ticks = 0
        self._bar_start_ts = 0.0
        self._pending_awards.clear()
        self._asr.hits = 0
        self._asr.total = 0
        self._asr.last_ratio = -1.0
        self._asr.last_heard = ""
