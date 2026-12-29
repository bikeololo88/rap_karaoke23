"""
midi_mapper.py — Полифонический транскриптор минусовки через Spotify basic-pitch (nmp.onnx).

Работает напрямую через onnxruntime (без TensorFlow/librosa/pretty_midi),
совместим с Python 3.14 и NumPy 2.x. Кэширует компактные аккордовые кластеры в JSON,
чтобы переключение сложностей оставалось мгновенным.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft

try:
    import onnxruntime as ort
    ORT_OK = True
except Exception:
    ort = None
    ORT_OK = False

BP_CACHE_VER = "v2"
BP_SR = 22050
BP_FFT_HOP = 256
BP_AUDIO_N = 43844
BP_OVL_FRAMES = 30
BP_OVL_HALF = BP_OVL_FRAMES // 2  # 15 кадров с каждой стороны окна
BP_OVL_SAMPLES = BP_OVL_FRAMES * BP_FFT_HOP
BP_WIN_HOP = BP_AUDIO_N - BP_OVL_SAMPLES
BP_FPS = BP_SR / float(BP_FFT_HOP)
BP_MIDI_BASE = 21

_BP_SESSION = None
_BP_INPUT_NAME = ""
_BP_OUT_NAMES: list[str] = []


def _find_onnx_path() -> Optional[Path]:
    """Ищет nmp.onnx без импорта basic_pitch (чтобы не сыпать warning про TensorFlow)."""
    try:
        spec = importlib.util.find_spec("basic_pitch")
        if spec and spec.submodule_search_locations:
            base = Path(list(spec.submodule_search_locations)[0])
            cand = base / "saved_models" / "icassp_2022" / "nmp.onnx"
            if cand.exists():
                return cand
    except Exception:
        pass
    local_cand = Path(__file__).resolve().parent / "models" / "nmp.onnx"
    return local_cand if local_cand.exists() else None


def is_available() -> bool:
    return bool(ORT_OK and _find_onnx_path() is not None)


def _get_session():
    global _BP_SESSION, _BP_INPUT_NAME, _BP_OUT_NAMES
    if _BP_SESSION is not None:
        return _BP_SESSION, _BP_INPUT_NAME, _BP_OUT_NAMES
    if not ORT_OK:
        return None, "", []
    onnx_p = _find_onnx_path()
    if onnx_p is None:
        return None, "", []
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    _BP_SESSION = sess
    _BP_INPUT_NAME = sess.get_inputs()[0].name
    _BP_OUT_NAMES = [o.name for o in sess.get_outputs()]
    return _BP_SESSION, _BP_INPUT_NAME, _BP_OUT_NAMES


def _harmonic_only(y22: np.ndarray, sr: int = BP_SR) -> np.ndarray:
    """Быстрый Fitzgerald HPSS на SciPy: вырезает кик/снейр/хэты, оставляя аккорды, 808-тон и лид."""
    if len(y22) < 2048:
        return y22
    _, _, Z = stft(y22, fs=sr, nperseg=1024, noverlap=768)
    mag = np.abs(Z).astype(np.float32)
    h_med = median_filter(mag, size=(1, 17))   # горизонтально -> тянущиеся тоны/аккорды
    p_med = median_filter(mag, size=(17, 1))   # вертикально -> короткие ударные атаки
    h2 = h_med * h_med
    p2 = p_med * p_med
    mask_h = h2 / (h2 + p2 + np.float32(1e-8))
    _, y_h = istft(Z * mask_h, fs=sr, nperseg=1024, noverlap=768)
    out = y_h[: len(y22)].astype(np.float32)
    if len(out) < len(y22):
        out = np.pad(out, (0, len(y22) - len(out)))
    return out


def _stitch_matrices(
    on_mat: np.ndarray,
    fr_mat: np.ndarray,
    win_starts_samp: list[int],
    total_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Сшивает окна в единую глобальную матрицу без разрыва длинных холдов и без накопления дрейфа."""
    total_frames = int(math.ceil(total_samples / float(BP_FFT_HOP))) + 32
    full_on = np.zeros((total_frames, 88), dtype=np.float32)
    full_fr = np.zeros((total_frames, 88), dtype=np.float32)
    c_start = BP_OVL_HALF
    c_end = on_mat.shape[1] - BP_OVL_HALF

    for wi, s0 in enumerate(win_starts_samp):
        f0 = int(round(s0 / float(BP_FFT_HOP)))
        g_lo = f0 + c_start
        g_hi = f0 + c_end
        src_lo = c_start + max(0, -g_lo)
        dst_lo = max(0, g_lo)
        dst_hi = min(total_frames, g_hi)
        cnt = dst_hi - dst_lo
        if cnt <= 0:
            continue
        full_on[dst_lo:dst_hi] = np.maximum(full_on[dst_lo:dst_hi], on_mat[wi, src_lo : src_lo + cnt])
        full_fr[dst_lo:dst_hi] = np.maximum(full_fr[dst_lo:dst_hi], fr_mat[wi, src_lo : src_lo + cnt])
    return full_on, full_fr


def _extract_raw_midi_notes(
    full_on: np.ndarray,
    full_fr: np.ndarray,
    onset_thresh: float = 0.45,
    frame_thresh: float = 0.28,
    min_dur_s: float = 0.08,
    midi_lo: int = 33,
    midi_hi: int = 96,
) -> list[tuple[float, float, int, float, float]]:
    """
    Извлекает (start_s, end_s, midi_pitch, vel, sustain_mean) из сшитой глобальной матрицы.
    Длинные аккорды и лиды больше не рвутся на границах 2-секундных окон.
    """
    k_lo = max(0, midi_lo - BP_MIDI_BASE)
    k_hi = min(88, midi_hi - BP_MIDI_BASE + 1)
    on_s = full_on[:, k_lo:k_hi]
    fr_s = full_fr[:, k_lo:k_hi]
    n_frames = on_s.shape[0]
    if n_frames < 4:
        return []

    mid = on_s[1 : n_frames - 1]
    prev_v = on_s[: n_frames - 2]
    next_v = on_s[2:n_frames]
    mask = (mid >= onset_thresh) & (mid >= prev_v) & (mid >= next_v)
    fs, ks = np.nonzero(mask)

    notes: list[tuple[float, float, int, float, float]] = []
    for df, dk in zip(fs.tolist(), ks.tolist()):
        f = 1 + df
        vel = float(on_s[f, dk])
        fe = f + 1
        low_run = 0
        # Не даём одной ноте тянуться поверх новой явной атаки той же клавиши
        while fe < n_frames:
            if fe > f + 3 and float(on_s[fe, dk]) >= onset_thresh + 0.08 and float(on_s[fe, dk]) >= float(on_s[fe - 1, dk]):
                break
            if float(fr_s[fe, dk]) >= frame_thresh:
                low_run = 0
            else:
                low_run += 1
                if low_run >= 2:
                    break
            fe += 1
        # Убираем завершающие 1–2 пустых кадра, которые запустили break
        fe_eff = max(f + 1, fe - low_run)
        dur = (fe_eff - f) / BP_FPS
        if dur < min_dur_s:
            continue
        # Средняя уверенность середины хвоста ([+0.15с .. -0.10с]) отличает настоящий сустейн от реверба/шума
        if dur >= 0.42:
            m_lo = min(fe_eff - 1, f + max(2, int(round(0.15 * BP_FPS))))
            m_hi = max(m_lo + 1, fe_eff - max(1, int(round(0.10 * BP_FPS))))
            sus_mean = float(np.mean(fr_s[m_lo:m_hi, dk]))
        else:
            sus_mean = float(np.mean(fr_s[f:fe_eff, dk]))
        ts = (f * BP_FFT_HOP) / float(BP_SR)
        pitch = BP_MIDI_BASE + k_lo + dk
        notes.append((ts, ts + dur, pitch, vel, sus_mean))

    notes.sort(key=lambda x: (x[2], x[0]))
    merged: list[tuple[float, float, int, float, float]] = []
    for s, e, p, v, sm in notes:
        if merged and merged[-1][2] == p and s - merged[-1][0] < 0.095:
            ps, pe, pp, pv, psm = merged[-1]
            merged[-1] = (ps, max(pe, e), pp, max(pv, v), max(psm, sm))
        else:
            merged.append((s, e, p, v, sm))
    merged.sort(key=lambda x: (x[0], -x[3]))
    return merged


def _cluster_notes(
    raw_notes: list[tuple[float, float, int, float, float]],
    cluster_win_s: float = 0.045,
) -> list[dict]:
    """
    Группирует одновременные MIDI-ноты в аккордовые кластеры.
    Уникальные классы высоты (pitch % 12) отличают настоящий аккорд (Bb+D+F+A -> 4)
    от одной октавно продублированной бас-ноты (C2+C3+C4 -> 1).
    """
    if not raw_notes:
        return []
    clusters: list[dict] = []
    cur: list[tuple[float, float, int, float, float]] = [raw_notes[0]]
    cur_t0 = raw_notes[0][0]

    def _flush(grp: list[tuple[float, float, int, float, float]]) -> None:
        # Оставляем доминирующие по силе ноты (до 8), чтобы шум не раздувал полифонию
        strong = sorted(grp, key=lambda x: x[3], reverse=True)
        max_v = strong[0][3]
        keep = [n for n in strong if n[3] >= max(0.42, max_v * 0.68)][:8]
        if not keep:
            return
        t_start = float(np.median([n[0] for n in keep]))
        # Длительность кластера: 65-й перцентиль (устойчив к одному короткому клику или длинному хвосту)
        durs = sorted(n[1] - n[0] for n in keep)
        dur = float(durs[min(len(durs) - 1, int(len(durs) * 0.65))])
        sus_mean = float(np.median([n[4] for n in keep]))
        pitches = sorted({int(n[2]) for n in keep})
        pcs = sorted({p % 12 for p in pitches})
        distinct_pcs = len(pcs)
        # Якорная высота — взвешенная по силе высота (лучше отражает мелодический контур)
        top_voice = max(keep, key=lambda x: x[3] * (1.0 + 0.01 * x[2]))
        anchor_pitch = int(top_voice[2])
        if distinct_pcs >= 2:
            kind = "chord"
        elif anchor_pitch < 50:
            kind = "bass"
        elif anchor_pitch >= 62:
            kind = "lead"
        else:
            kind = "single"
        clusters.append({
            "time": round(t_start, 4),
            "dur": round(min(2.4, max(0.08, dur)), 3),
            "sustain_mean": round(sus_mean, 3),
            "anchor_pitch": anchor_pitch,
            "pitches": pitches,
            "pcs": pcs,
            "distinct_pcs": int(distinct_pcs),
            "strength": round(float(max_v), 3),
            "kind": kind,
        })

    for n in raw_notes[1:]:
        if n[0] - cur_t0 <= cluster_win_s:
            cur.append(n)
        else:
            _flush(cur)
            cur = [n]
            cur_t0 = n[0]
    _flush(cur)
    clusters.sort(key=lambda c: c["time"])
    return clusters


def transcribe_basic_pitch_clusters(
    inst_path: Path,
    track_hash: str,
    cache_dir: Optional[Path] = None,
) -> list[dict]:
    """
    Возвращает список полифонических аккордовых кластеров через Spotify basic-pitch (ONNX).
    Если onnxruntime или nmp.onnx недоступны — возвращает [].
    """
    bp_file: Optional[Path] = None
    if cache_dir is not None and track_hash:
        cache_dir.mkdir(parents=True, exist_ok=True)
        bp_file = cache_dir / f"{track_hash}_bp_{BP_CACHE_VER}.json"
        if bp_file.exists():
            try:
                data = json.loads(bp_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass

    sess, in_name, out_names = _get_session()
    if sess is None:
        return []

    try:
        y, sr = sf.read(str(inst_path), dtype="float32")
        mono = y.mean(axis=1) if y.ndim > 1 else y
        if len(mono) < sr:
            return []
        # Убираем инфразвук ниже 55 Гц, чтобы 808-саб не дублировал фантомные ноты
        sos = butter(2, 55.0, btype="highpass", fs=sr, output="sos")
        mono = sosfiltfilt(sos, mono).astype(np.float32)

        g = math.gcd(BP_SR, int(sr))
        y22 = resample_poly(mono, BP_SR // g, int(sr) // g).astype(np.float32)
        # HPSS (SciPy): убираем щелчки снейра/кика/хэтов до транскрипции — ноты и аккорды становятся чище!
        y22 = _harmonic_only(y22, sr=BP_SR)
        mx = float(np.max(np.abs(y22)))
        if mx > 1e-4:
            y22 = y22 / mx * 0.90

        # Паддинг как в официальном basic-pitch (половина перекрытия спереди)
        pad_front = BP_OVL_SAMPLES // 2
        y_pad = np.concatenate([np.zeros((pad_front,), dtype=np.float32), y22])
        win_starts: list[int] = []
        wins: list[np.ndarray] = []
        for i in range(0, len(y_pad), BP_WIN_HOP):
            w = y_pad[i : i + BP_AUDIO_N]
            if len(w) < BP_AUDIO_N:
                w = np.pad(w, (0, BP_AUDIO_N - len(w)))
            wins.append(w)
            win_starts.append(i - pad_front)

        # Инференс батчами по 32 окна (~50 с на батч), чтобы не есть лишний RAM
        onset_parts: list[np.ndarray] = []
        frame_parts: list[np.ndarray] = []
        on_idx: Optional[int] = None
        fr_idx: Optional[int] = None
        bs = 32
        for b0 in range(0, len(wins), bs):
            batch = np.stack(wins[b0 : b0 + bs], axis=0)[:, :, None].astype(np.float32)
            outs = sess.run(None, {in_name: batch})
            if on_idx is None:
                cands_88 = [idx for idx, arr in enumerate(outs) if arr.shape[-1] == 88]
                if len(cands_88) < 2:
                    return []
                a, b = cands_88[0], cands_88[1]
                # Голова onset всегда заметно разреженнее головы frame activation
                if int((outs[a] > 0.5).sum()) <= int((outs[b] > 0.5).sum()):
                    on_idx, fr_idx = a, b
                else:
                    on_idx, fr_idx = b, a
            onset_parts.append(outs[on_idx])
            frame_parts.append(outs[fr_idx])

        on_mat = np.concatenate(onset_parts, axis=0)
        fr_mat = np.concatenate(frame_parts, axis=0)
        full_on, full_fr = _stitch_matrices(on_mat, fr_mat, win_starts, len(y22))
        raw_notes = _extract_raw_midi_notes(full_on, full_fr)
        clusters = _cluster_notes(raw_notes)

        if bp_file is not None:
            try:
                bp_file.write_text(json.dumps(clusters, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return clusters
    except Exception:
        return []
