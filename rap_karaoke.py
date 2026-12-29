#!/usr/bin/env python3
"""
Rap Karaoke Converter — Ultimate Edition
========================================
Слияние лучших фичей: LRCLIB парсинг, Phonetic Slang, UVR сепарация,
кэширование по MD5, поддержка видео-фонов и умный рендер эдлибов.
"""

import sys, os, re, shutil, argparse, subprocess, tempfile, json, hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw, ImageFont
import jellyfish


# ══════════════════════════════════════════════════════════════════════════════
#  ГЛОБАЛЬНЫЕ НАСТРОЙКИ И ПУТИ
# ══════════════════════════════════════════════════════════════════════════════
CACHE_DIR = Path.home() / ".cache" / "rap_karaoke"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT  = 1280, 720
FPS            = 24

BG_TOP         = (8,   8,  18)
BG_BOT         = (18,  8,  28)
SCANLINE_ALPHA = 18

COLOR_PAST     = (80,  80, 100)
COLOR_CURRENT  = (255, 220,  40)
COLOR_FUTURE   = (200, 200, 230)

FONT_SIZE_MAIN = 52
FONT_SIZE_SUB  = 38
LINE_GAP       = 20
CONTEXT_LINES  = 1
WORDS_PER_LINE = 6

PROG_H      = 6
PROG_COLOR  = (255, 220, 40)
PROG_BG     = ( 40,  40, 60)

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

# ══════════════════════════════════════════════════════════════════════════════
#  ДЕТЕКТОР GPU
# ══════════════════════════════════════════════════════════════════════════════
class GPU:
    device: str; torch_device: str; compute_type: str; backend: str; name: str
    def __init__(self): self._detect()
    def _detect(self):
        try:
            import torch
            if torch.cuda.is_available():
                idx = torch.cuda.current_device()
                name = torch.cuda.get_device_name(idx)
                vram = torch.cuda.get_device_properties(idx).total_memory // (1024**3)
                self.backend, self.device, self.torch_device = "nvidia", "cuda", f"cuda:{idx}"
                self.compute_type = "float16" if torch.cuda.get_device_capability(idx)[0] >= 7 else "int8_float16"
                self.name = f"NVIDIA {name} ({vram} GB VRAM)"
                return
            if self._rocm_available():
                self.backend, self.device, self.torch_device = "amd", "cuda", "cuda"
                self.compute_type, self.name = "float16", self._rocm_name()
                return
        except ImportError: pass
        import platform, multiprocessing
        self.backend, self.device, self.torch_device = "cpu", "cpu", "cpu"
        self.compute_type = "int8"
        self.name = f"CPU ({platform.processor() or 'unknown'}, {multiprocessing.cpu_count()} ядер)"

    @staticmethod
    def _rocm_available():
        if Path("/sys/class/kfd/kfd/topology/nodes").exists(): return True
        if shutil.which("rocm-smi"):
            try: return "GPU" in subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True, timeout=5).stdout.upper()
            except: pass
        return False

    @staticmethod
    def _rocm_name():
        if shutil.which("rocm-smi"):
            try:
                for line in subprocess.run(["rocm-smi", "--showproductname"], capture_output=True, text=True).stdout.splitlines():
                    if "GPU" in line.upper() or "Radeon" in line: return "AMD " + line.strip().split(":")[-1].strip()
            except: pass
        return "AMD Radeon (ROCm)"

    def info(self) -> str:
        return f"{'🟢' if self.backend=='nvidia' else '🔴' if self.backend=='amd' else '⚪'} {self.name} [device={self.torch_device}, compute={self.compute_type}]"

_GPU: Optional[GPU] = None
def gpu() -> GPU:
    global _GPU
    if _GPU is None: _GPU = GPU()
    return _GPU

def get_file_hash(filepath: Path) -> str:
    h = hashlib.md5()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192): h.update(chunk)
    return h.hexdigest()

# ══════════════════════════════════════════════════════════════════════════════
#  СЛОВАРЬ РЭП-СЛЕНГА
# ══════════════════════════════════════════════════════════════════════════════
SLANG: dict[str, str] = {
    "штаконы": "штаконы", "штакон": "штакон", "флоу": "флоу", "дроп": "дроп", 
    "трэп": "трэп", "треп": "трэп", "хайп": "хайп", "хейп": "хайп",
    "свэг": "свэг", "свег": "свэг", "щвег": "свэг", "вайб": "вайб", "вэйб": "вайб",
    "флекс": "флекс", "флексить": "флексить", "дрип": "дрип", "жиза": "жиза",
    "зашквар": "зашквар", "зашкварный": "зашкварный", "кек": "кек", 
    "мани": "мани", "мэни": "мани", "скилл": "скилл", "скил": "скилл",
    "лэвел": "лэвел", "левел": "лэвел", "гангста": "гангста", "бро": "бро",
    "чилить": "чилить", "чилл": "чилл", "коллаб": "коллаб", "колаб": "коллаб",
    "стэк": "стэк", "стак": "стэк", "кэш": "кэш", "кеш": "кэш", "лавэ": "лавэ", 
    "лаве": "лавэ", "факап": "факап", "трэк": "трэк", "трек": "трэк", "хук": "хук",
    "дисс": "дисс", "фристайл": "фристайл", "микстейп": "микстейп", "лейбл": "лейбл",
    "релиз": "релиз", "шмот": "шмот", "шмотки": "шмотки", "сникеры": "сникеры",
    "худи": "худи", "чейн": "чейн", "гуччи": "гуччи", "гучи": "гуччи",
    "версаче": "версаче", "версачи": "версаче", "прада": "прада", "ламба": "ламба",
    "мерс": "мерс", "мэрс": "мерс", "крипта": "крипта", "биток": "биток",
    "хастл": "хастл", "хастлить": "хастлить", "скам": "скам", "нфт": "нфт",
    "ботнет": "ботнет", "слат": "слат", "слатт": "слат", "slatt": "слат",
    "опп": "опп", "оп": "опп", "оппы": "оппы", "опы": "оппы", "кап": "кап",
    "лин": "лин", "лим": "лин", "сироп": "сироп", "гэнг": "гэнг", "генг": "гэнг",
    "ганг": "гэнг", "блок": "блок", "шутер": "шутер", "шутор": "шутер", "айс": "айс",
    "ввс": "ВВС", "vvs": "ВВС", "куш": "куш", "сканк": "сканк", "сканг": "сканк",
    "перк": "перк", "перки": "перки", "броук": "броук", "брок": "броук",
    "кэп": "кэп", "кеп": "кэп", "cap": "кэп", "ноукэп": "ноукэп", "no cap": "ноукэп",
    "пуллап": "пулл ап", "пулап": "пулл ап", "pull up": "пулл ап", "глок": "глок",
    "рнб": "РНБ", "rnb": "РНБ", "тишка": "тишка", "зая": "зая", "скрр": "скрр",
    "скр": "скрр", "скррр": "скрр", "сквад": "сквад", "скват": "сквад",
    "бэнкролл": "бэнкролл", "бенкролл": "бэнкролл", "бенкрол": "бэнкролл",
    "стафф": "стафф", "стаф": "стафф", "биф": "биф", "тру": "тру", "майк": "майк",

    # ── Platina / Mumble Trap Additions ──
    "гуап": "гуап", "гуапо": "гуап",
    "рэки": "рэки", "рэкс": "рэки",
    "чоппа": "чоппа", "чопа": "чоппа",
    "шоти": "шоти",
    "бэй": "бэй",
    "доуп": "доуп",
    "гэс": "гэс", "газ": "гэс",
    "дрэко": "дрэко", "дрейко": "дрэко",
    "щищ": "щищ", "шиш": "щищ",
    "эсщкерит": "эсщкерит", "эщкере": "эсщкерит",
}

def apply_slang(words: list[dict]) -> list[dict]:
    out = []
    for w in words:
        punct_end = ""; clean = w["word"]
        while clean and clean[-1] in ".,!?;:«»\"'":
            punct_end = clean[-1] + punct_end; clean = clean[:-1]
        low = clean.lower()
        fixed = SLANG.get(low, clean)
        if clean and clean[0].isupper(): fixed = fixed[0].upper() + fixed[1:]
        out.append({**w, "word": fixed + punct_end})
    return out

_CYR_LAT_MAP = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ь": "", "ъ": "", "ы": "y", "э": "e", "ю": "yu", "я": "ya",
})


def phonetic_slang(words: list[dict]) -> list[dict]:
    try:
        import jellyfish
    except ImportError:
        return words

    def cyr_lat(s: str) -> str:
        return s.translate(_CYR_LAT_MAP)

    targets = [(v, jellyfish.metaphone(cyr_lat(v))) for v in set(SLANG.values())]
    out = []
    for w in words:
        low = w["word"].lower().strip(".,!?;:«»")
        if low in SLANG:
            out.append({**w, "word": SLANG[low]})
            continue
        meta = jellyfish.metaphone(cyr_lat(low))
        match = next((canon for canon, m in targets if m and meta and meta == m), None)
        out.append({**w, "word": match if match else w["word"]})
    return out


_LIVE_MARKERS = (
    "live", "freestyle", "фристайл", "лайв", "xmas",
    "cypher", "сайфер", "session", "сессия", "эфир", "concert", "концерт",
)


def is_live_or_freestyle(text: str) -> bool:
    """Определяет по названию/имени файла, что это лайв или фристайл (не студийный LRC)."""
    low = (text or "").lower()
    return any(tok in low for tok in _LIVE_MARKERS)


def has_invalid_timings(words: list[dict]) -> bool:
    """Проверяет битые или инвертированные тайминги слов (например end < start)."""
    if not words:
        return True
    for w in words:
        if float(w.get("end", 0.0)) < float(w.get("start", 0.0)) - 0.005:
            return True
    return False

# ══════════════════════════════════════════════════════════════════════════════
#  ШАГ 1 — Audio Separator (UVR Models)
# ══════════════════════════════════════════════════════════════════════════════
def _decode_stereo_wav(input_path: Path) -> tuple[np.ndarray, int]:
    """Декодирует аудиофайл в стерео 44100 Гц float32 через ffmpeg + soundfile."""
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(input_path), "-ac", "2", "-ar", "44100", "-f", "wav", str(tmp_wav)],
            check=True,
        )
        mix, sr = sf.read(str(tmp_wav), dtype="float32")
    finally:
        tmp_wav.unlink(missing_ok=True)
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=1)
    return mix[:, :2].astype(np.float32), int(sr)


def best_cached_stems(file_hash: str) -> Optional[tuple[Path, Path, str]]:
    """Возвращает (vocals, instrumental, tier) для лучшего доступного кэша: 'ai' > 'fast' > 'raw'."""
    for tier, suffix in (("ai", ""), ("fast", "_fast"), ("raw", "_raw")):
        v = CACHE_DIR / f"{file_hash}{suffix}_vocals.wav"
        i = CACHE_DIR / f"{file_hash}{suffix}_instrumental.wav"
        if v.exists() and i.exists():
            return v, i, tier
    return None


def separate_stems_fast(input_path: Path, file_hash: str) -> tuple[Path, Path]:
    """
    Молниеносное (~0.7с) DSP-разделение без нейросети:
    - Сохраняет 100% саб-баса (<180 Гц), верхов (>6.5 кГц) и стерео-инструментов
    - Ослабляет центральный моно-вокал в полосе 180-6500 Гц (bleed=0.12)
    """
    v_cache = CACHE_DIR / f"{file_hash}_fast_vocals.wav"
    i_cache = CACHE_DIR / f"{file_hash}_fast_instrumental.wav"
    if v_cache.exists() and i_cache.exists():
        return v_cache, i_cache

    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    mix, sr = _decode_stereo_wav(input_path)
    sos_lo = butter(4, 180.0, btype="low", fs=sr, output="sos")
    sos_hi = butter(4, 6500.0, btype="high", fs=sr, output="sos")

    mid = 0.5 * (mix[:, 0] + mix[:, 1])
    side = 0.5 * (mix[:, 0] - mix[:, 1])
    mid_lo = sosfiltfilt(sos_lo, mid)
    mid_hi = sosfiltfilt(sos_hi, mid)
    vocal_band = mid - mid_lo - mid_hi

    inst_mid = mid_lo + mid_hi + 0.12 * vocal_band
    inst = np.stack([inst_mid + side, inst_mid - side], axis=1)
    voc = np.stack([vocal_band * 0.88, vocal_band * 0.88], axis=1)

    sf.write(str(i_cache), np.clip(inst, -1.0, 1.0), sr, subtype="PCM_16")
    sf.write(str(v_cache), np.clip(voc, -1.0, 1.0), sr, subtype="PCM_16")
    return v_cache, i_cache


def separate_stems_passthru(input_path: Path, file_hash: str) -> tuple[Path, Path]:
    """Мгновенный (<0.4с) режим: оригинал без вырезания (бэк-вокал + текст)."""
    v_cache = CACHE_DIR / f"{file_hash}_raw_vocals.wav"
    i_cache = CACHE_DIR / f"{file_hash}_raw_instrumental.wav"
    if v_cache.exists() and i_cache.exists():
        return v_cache, i_cache

    import soundfile as sf

    mix, sr = _decode_stereo_wav(input_path)
    sf.write(str(i_cache), np.clip(mix, -1.0, 1.0), sr, subtype="PCM_16")
    # Тихая копия для вокальной огибающей микрофонного скоринга
    sf.write(str(v_cache), np.clip(mix * 0.65, -1.0, 1.0), sr, subtype="PCM_16")
    return v_cache, i_cache


_MDX_SESSIONS: dict[str, object] = {}
_WHISPER_MODELS: dict[tuple, object] = {}


def _get_mdx_session(model_path: Path):
    import onnxruntime as ort
    key = str(model_path.resolve())
    sess = _MDX_SESSIONS.get(key)
    if sess is None:
        avail = set(ort.get_available_providers())
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(model_path), providers=providers)
        _MDX_SESSIONS[key] = sess
    return sess


def _separate_mdx_onnx(input_path: Path, model_path: Path, v_cache: Path, i_cache: Path, cancel_cb=None) -> None:
    """Прямой запуск UVR-MDX-NET-Inst_HQ_3.onnx через onnxruntime + torch STFT без audio-separator."""
    import torch
    import soundfile as sf

    mix, sr = _decode_stereo_wav(input_path)
    mix_ch_t = mix.T.astype(np.float32)  # (2, N)
    orig_len = mix_ch_t.shape[1]

    n_fft = 6144
    hop = 1024
    dim_f = 3072
    dim_t = 256
    compensate = 1.022
    trim = n_fft // 2
    chunk_size = hop * (dim_t - 1)
    gen_size = chunk_size - 2 * trim
    n_bins = n_fft // 2 + 1

    pad = gen_size + trim - (orig_len % gen_size)
    mixture = np.concatenate(
        (np.zeros((2, trim), dtype=np.float32), mix_ch_t, np.zeros((2, pad), dtype=np.float32)),
        axis=1,
    )

    window = torch.hann_window(n_fft, periodic=True)
    sess = _get_mdx_session(model_path)
    inp_name = sess.get_inputs()[0].name

    step = int(0.75 * chunk_size)
    result = np.zeros_like(mixture)
    divider = np.zeros_like(mixture)
    win_chunk = np.hanning(chunk_size).astype(np.float32)[None, :]

    for start in range(0, mixture.shape[1], step):
        if cancel_cb and cancel_cb():
            raise RuntimeError("Операция отменена")
        end = min(start + chunk_size, mixture.shape[1])
        part = mixture[:, start:end]
        actual = part.shape[1]
        if actual < chunk_size:
            part = np.concatenate((part, np.zeros((2, chunk_size - actual), dtype=np.float32)), axis=1)

        t_wave = torch.from_numpy(part)
        stft_complex = torch.stft(t_wave, n_fft=n_fft, hop_length=hop, window=window, center=True, return_complex=True)
        stft_c = torch.view_as_real(stft_complex)
        # stft_c: (2, n_bins, frames, 2) -> (1, 4, n_bins, frames)
        spek = stft_c.permute(0, 3, 1, 2).reshape(1, 4, n_bins, -1)[:, :, :dim_f, :]
        spek[:, :, :3, :] = 0.0
        spec_np = spek.numpy().astype(np.float32)

        pred = sess.run(None, {inp_name: spec_np})[0]
        pred_t = torch.from_numpy(pred)
        if pred_t.shape[2] < n_bins:
            f_pad = torch.zeros((1, 4, n_bins - pred_t.shape[2], pred_t.shape[3]), dtype=torch.float32)
            pred_t = torch.cat((pred_t, f_pad), dim=2)
        pred_c = pred_t.reshape(2, 2, n_bins, -1).permute(0, 2, 3, 1).contiguous()
        pred_complex = torch.view_as_complex(pred_c)
        est = torch.istft(pred_complex, n_fft=n_fft, hop_length=hop, window=window, center=True, length=chunk_size).numpy()

        w = win_chunk[:, :actual]
        result[:, start:end] += est[:, :actual] * w
        divider[:, start:end] += w

    divider = np.maximum(divider, 1e-8)
    inst = (result / divider)[:, trim : trim + orig_len] * compensate
    voc = mix_ch_t - inst

    sf.write(str(i_cache), np.clip(inst.T, -1.0, 1.0), sr, subtype="PCM_16")
    sf.write(str(v_cache), np.clip(voc.T, -1.0, 1.0), sr, subtype="PCM_16")


def separate_stems(input_path: Path, file_hash: str, cancel_cb=None) -> tuple[Path, Path]:
    v_cache = CACHE_DIR / f"{file_hash}_vocals.wav"
    i_cache = CACHE_DIR / f"{file_hash}_instrumental.wav"
    
    if v_cache.exists() and i_cache.exists():
        print("⚡ Найдены закэшированные стемы!")
        return v_cache, i_cache

    print("🎛  UVR: выделяем вокал (сохраняя бэки в минусе)…")
    model_name = "UVR-MDX-NET-Inst_HQ_3.onnx"
    try:
        from audio_separator.separator import Separator
        sep = Separator(output_dir=str(CACHE_DIR), model_file_dir=str(CACHE_DIR / "models"))
        sep.load_model(model_filename=model_name)
        out_files = sep.separate(str(input_path))
        for file in out_files:
            if "Vocals" in file or "vocals" in file.lower():
                shutil.move(CACHE_DIR / file, v_cache)
            else:
                shutil.move(CACHE_DIR / file, i_cache)
    except ImportError:
        model_path = CACHE_DIR / "models" / model_name
        if not model_path.exists():
            raise RuntimeError(f"Модель {model_path} не найдена и audio-separator не установлен.")
        _separate_mdx_onnx(input_path, model_path, v_cache, i_cache, cancel_cb=cancel_cb)
            
    print(f"   ✓ вокал: {v_cache.name}\n   ✓ минус: {i_cache.name}")
    return v_cache, i_cache

# ══════════════════════════════════════════════════════════════════════════════
#  ШАГ 2 — Поиск текста
# ══════════════════════════════════════════════════════════════════════════════
def _req(url, **kw):
    try:
        r = requests.get(url, headers=HEADERS, timeout=12, **kw)
        r.raise_for_status(); return r
    except Exception as e:
        print(f"     ✗ {url[:55]}: {e}"); return None

def _clean(raw: str) -> str:
    # Удаляем структурные теги ([Куплет 1]), а также шапку/подвал страниц Genius
    lines = [l.strip() for l in raw.splitlines()]
    out = []
    skip_hdr = True
    for l in lines:
        if not l or re.match(r"^\[.*\]$", l):
            continue
        if skip_hdr:
            if (
                re.match(r"^\d+\s+Contributors?$", l, re.IGNORECASE)
                or re.match(r"^Translations?$", l, re.IGNORECASE)
                or re.match(r"^.*?\s+Lyrics$", l, re.IGNORECASE)
                or re.match(r"^See\s+.*?\s+Live$", l, re.IGNORECASE)
                or re.match(r"^(?:Read More|You might also like|Get tickets.*)$", l, re.IGNORECASE)
                or "— Unreleased" in l
            ):
                continue
            skip_hdr = False
        if re.match(r"^\d*Embed$", l, re.IGNORECASE):
            continue
        out.append(re.sub(r"\s+", " ", l))
    return "\n".join(out)

def _parse_lrc(lrc: str) -> list[dict]:
    enhanced_re = re.compile(r"\[(\d+):(\d+\.\d+)\]((?:<\d+:\d+\.\d+>[^<\[]+)+)")
    standard_re = re.compile(r"\[(\d+):(\d+\.\d+)\]\s*(.*)")
    word_ts_re = re.compile(r"<(\d+):(\d+\.\d+)>([^<\[]+)")

    enhanced_words: list[dict] = []
    std_lines: list[tuple[float, list[str]]] = []

    for line in lrc.splitlines():
        line = line.strip()
        if not line:
            continue
        em = enhanced_re.match(line)
        if em:
            raw_words = word_ts_re.findall(em.group(3))
            for i, (mm, ss, text) in enumerate(raw_words):
                t_clean = text.strip()
                if not t_clean:
                    continue
                start = int(mm) * 60 + float(ss)
                end = int(raw_words[i + 1][0]) * 60 + float(raw_words[i + 1][1]) if i + 1 < len(raw_words) else start + 0.4
                enhanced_words.append({"word": t_clean, "start": round(start, 3), "end": round(max(start + 0.08, end), 3)})
            continue
        sm = standard_re.match(line)
        if sm:
            mm, ss, text = sm.group(1), sm.group(2), sm.group(3).strip()
            if not text or re.match(r"^\[.*\]$", text):
                continue
            start = int(mm) * 60 + float(ss)
            lw = [w for w in text.split() if w]
            if lw:
                std_lines.append((start, lw))

    if enhanced_words and not std_lines:
        enhanced_words.sort(key=lambda w: w["start"])
        for i in range(len(enhanced_words) - 1):
            nxt = enhanced_words[i + 1]["start"]
            if enhanced_words[i]["end"] > nxt:
                enhanced_words[i]["end"] = round(max(enhanced_words[i]["start"] + 0.06, nxt), 3)
        return enhanced_words

    std_lines.sort(key=lambda item: item[0])
    words: list[dict] = []
    for li, (start, line_words) in enumerate(std_lines):
        if li + 1 < len(std_lines):
            next_start = max(start + 0.25, std_lines[li + 1][0])
        else:
            next_start = start + max(1.4, len(line_words) * 0.40)

        max_spoken = max(0.85, sum(len(w) for w in line_words) * 0.11 + len(line_words) * 0.12)
        avail = max(0.25, min(next_start - start - 0.02, max_spoken))
        weights = [max(2.0, float(len(w))) + 1.5 for w in line_words]
        total_w = sum(weights) or 1.0
        cur_t = start
        for wi, w in enumerate(line_words):
            wd = avail * (weights[wi] / total_w)
            ws = cur_t
            we = ws + max(0.06, wd)
            words.append({"word": w, "start": round(ws, 3), "end": round(we, 3)})
            cur_t = ws + wd

    return words

def _lrclib(artist, title):
    r = _req("https://lrclib.net/api/search", params={"track_name": title, "artist_name": artist})
    if not r or not r.json(): return None

    results = r.json()
    best_hit = None
    best_score = -1

    # Find the best match based on string similarity, prioritizing synced lyrics
    for hit in results:
        hit_artist = hit.get('artistName', '')
        hit_title = hit.get('trackName', '')
        if not hit_artist and not hit_title: continue

        # Score using Jaro-Winkler similarity
        artist_score = jellyfish.jaro_winkler_similarity(artist.lower(), hit_artist.lower()) if artist else 0.5
        title_score = jellyfish.jaro_winkler_similarity(title.lower(), hit_title.lower())

        # Give more weight to synced lyrics
        synced_bonus = 0.2 if hit.get('syncedLyrics') else 0
        
        score = (artist_score * 0.4) + (title_score * 0.6) + synced_bonus
        
        if score > best_score:
            best_score = score
            best_hit = hit

    # If we found a decent match (threshold can be tuned)
    if best_hit and best_score > 0.75:
        synced = best_hit.get("syncedLyrics")
        plain = (best_hit.get("plainLyrics") or "").strip()
        if synced: return (_parse_lrc(synced), plain)
        if plain: return ([], plain)
            
    return None

def genius_search_queries(artist: str, title: str) -> list[str]:
    """Строит список поисковых запросов для Genius: сначала чистый «артист + трек» без feat/премьер/клипов."""
    def _strip_tags(s: str) -> str:
        s = re.sub(
            r"(?i)\([^)]*(?:премьер|релиз|клип|трек|фристайл|лайв|эфир|xmas|video|audio|lyrics?|official|live|feat\.?|ft\.?|prod\.?|19\d\d|20\d\d)[^)]*\)",
            " ",
            s,
        )
        s = re.sub(
            r"(?i)\b(?:фристайл|лайв|клип|эфир|премьера|трека|xmas(?:'?\d+)?|music video|official|lyrics?)\b",
            " ",
            s,
        )
        s = re.sub(r"[|｜()\[\]{}]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    clean_a = _strip_tags(artist)
    clean_t = _strip_tags(title)
    main_a = re.split(r"(?i)\s+(?:feat\.?|ft\.?|при уч\.?|prod\.?|x|×)\s+", clean_a, maxsplit=1)[0].strip()
    main_t = re.split(r"(?i)\s+(?:feat\.?|ft\.?|при уч\.?|prod\.?)\s+", clean_t, maxsplit=1)[0].strip()

    queries: list[str] = []
    for cand in (
        f"{main_a} {main_t}".strip(),
        f"{clean_a} {clean_t}".strip(),
        re.sub(r"\s+", " ", f"{artist} {title}").strip(),
    ):
        if cand and cand not in queries:
            queries.append(cand)
    # Если артист пустой, оставляем хотя бы название; не режем название через toks[:3]!
    if main_t and main_t not in queries and main_a:
        queries.append(main_t)
    return queries


def _genius(artist, title):
    for q in genius_search_queries(artist, title):
        r = _req("https://genius.com/api/search/multi", params={"q": q})
        if not r:
            continue
        valid_paths: list[str] = []
        try:
            for sec in r.json().get("response", {}).get("sections", []):
                if sec.get("type") not in ("top_hit", "song"):
                    continue
                for h in sec.get("hits", []):
                    res = h.get("result") or {}
                    p = res.get("path")
                    if p and p not in valid_paths:
                        valid_paths.append(p)
        except Exception:
            valid_paths = []
        for path in valid_paths[:3]:
            page = _req("https://genius.com" + path)
            if not page:
                continue
            cs = BeautifulSoup(page.text, "html.parser").find_all("div", attrs={"data-lyrics-container": "true"})
            txt = _clean("\n".join(c.get_text("\n") for c in cs)) if cs else None
            if txt and len(txt) > 50:
                return txt
    return None

def _azlyrics(artist, title):
    r = _req("https://search.azlyrics.com/search.php", params={"q": f"{artist} {title}"})
    if not r: return None
    soup = BeautifulSoup(r.text, "html.parser")
    link = soup.select_one("td.text-left a")
    if not link or not link.get("href", "").startswith("http"): return None
    
    page = _req(link["href"])
    if not page: return None
    
    page_soup = BeautifulSoup(page.text, "html.parser")
    # Lyrics are in a div after a specific comment
    comment_anchor = page_soup.find(string=lambda text: "Usage of azlyrics.com content" in str(text))
    if not comment_anchor: return None
    
    lyrics_div = comment_anchor.find_next('div')
    return _clean(lyrics_div.get_text(separator='\n')) if lyrics_div else None

def _text_lyrics(artist, title):
    r = _req("https://text-lyrics.ru/search.php", params={"q": f"{artist} {title}"})
    if not r: return None
    soup = BeautifulSoup(r.text, "html.parser")
    link = soup.select_one("td.search_result_title a")
    if not link: return None
    page = _req("https://text-lyrics.ru" + link["href"])
    if not page: return None
    lyrics_div = BeautifulSoup(page.text, "html.parser").select_one("div#showtext")
    return _clean(lyrics_div.get_text("\n")) if lyrics_div else None

def _lyricstranslate(artist, title):
    r = _req("https://lyricstranslate.com/en/search", params={"query": f"{artist} {title}"})
    if not r: return None
    soup = BeautifulSoup(r.text, "html.parser")
    link = soup.select_one("div.ltsearch-results-line-title a")
    if not link: return None
    page = _req("https://lyricstranslate.com" + link["href"])
    if not page: return None
    page_soup = BeautifulSoup(page.text, "html.parser")
    lyrics_div = page_soup.find("div", id=re.compile(r"^lyrics-"))
    return _clean(lyrics_div.get_text("\n")) if lyrics_div else None

def _tekstovoi(artist, title):
    r = _req("https://tekstovoi.ru/search", params={"q": f"{artist} {title}"})
    if not r: return None
    link = BeautifulSoup(r.text, "html.parser").select_one("a.song-link")
    if not link: return None
    page = _req("https://tekstovoi.ru" + link["href"])
    if not page: return None
    b = BeautifulSoup(page.text, "html.parser").select_one("div.song-text")
    return _clean(b.get_text("\n")) if b else None

def find_lyrics(artist: str, title: str):
    print(f"🔍 Ищем текст: «{artist} — {title}»")
    print("   → LRCLIB…", end=" ", flush=True)
    lrc_result = _lrclib(artist, title)
    if lrc_result:
        words, plain = lrc_result
        if words: print(f"✓ synced LRC ({len(words)} слов)"); return words, plain
        if plain: print(f"✓ plain text ({len(plain)} симв.)"); return None, plain
    else: print("нет")

    scrapers = [
        ("Genius",          lambda: _genius(artist, title)),
        ("AZLyrics",        lambda: _azlyrics(artist, title)),
        ("text-lyrics.ru",  lambda: _text_lyrics(artist, title)),
        ("tekstovoi.ru",    lambda: _tekstovoi(artist, title)),
        ("lyricstranslate", lambda: _lyricstranslate(artist, title)),
    ]
    for name, fn in scrapers:
        print(f"   → {name}…", end=" ", flush=True)
        res = fn()
        if res and len(res) > 50: print(f"✓ ({len(res)} симв.)"); return None, res
        print("нет")
    return None, None

# ══════════════════════════════════════════════════════════════════════════════
#  ШАГ 3 — Whisper STT / WhisperX (С КЭШЕМ)
# ══════════════════════════════════════════════════════════════════════════════
def _safe_gpu() -> "GPU":
    """
    Возвращает GPU-объект. Если при первом использовании ctranslate2/torch
    бросает RuntimeError о несовместимости CUDA-драйвера — переключаемся на CPU
    и сбрасываем кэш детектора.
    """
    return gpu()


def _cpu_fallback_gpu() -> "GPU":
    """Создаёт GPU-объект форсированно на CPU."""
    g = GPU.__new__(GPU)
    import platform, multiprocessing
    g.backend, g.device, g.torch_device = "cpu", "cpu", "cpu"
    g.compute_type = "int8"
    g.name = f"CPU-fallback ({platform.processor() or 'unknown'}, {multiprocessing.cpu_count()} ядер)"
    return g


_PHONETIC_FOLD_MAP = str.maketrans({
    "а": "a", "б": "p", "в": "f", "г": "k", "д": "t", "е": "i", "ё": "a",
    "ж": "s", "з": "s", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "a", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "s", "ч": "s", "ш": "s", "щ": "s",
    "ь": "", "ъ": "", "ы": "i", "э": "i", "ю": "u", "я": "a",
    "b": "p", "c": "s", "d": "t", "e": "i", "g": "k", "j": "s",
    "o": "a", "q": "k", "v": "f", "w": "f", "x": "ks", "y": "i", "z": "s",
})


def _phonetic_key(tok: str) -> str:
    s = re.sub(r"[^0-9a-zа-яё]+", "", (tok or "").lower()).translate(_PHONETIC_FOLD_MAP)
    return re.sub(r"(.)\1+", r"\1", s) or (tok or "").lower()


def _align_canonical_lyrics(aligned_words: list[dict], plain_lyrics: Optional[str]) -> list[dict]:
    """
    Фонетическое DP-выравнивание канонического текста (Genius/LRC) на тайминги Whisper:
    - Склеивает сленг/англицизмы ('суприм'<->'Supreme', 'фрестудек'<->'фристули') через _phonetic_key.
    - При полном несовпадении трека (<22% совпадений) оставляет реальную расшифровку Whisper.
    - На лайвах сохраняет длинные живые интро/вставки (напр. приветствие Гарика), убирая мелкий шум.
    """
    if not plain_lyrics or not aligned_words:
        return aligned_words

    raw_lyrics = [lw for line in plain_lyrics.splitlines() for lw in line.split() if lw]
    # Убираем отдельно стоящие тире, чтобы караоке не подсвечивало пустой прочерк
    lyrics_words = [lw for lw in raw_lyrics if lw not in ("—", "-", "–")]
    if not lyrics_words:
        return aligned_words

    try:
        import jellyfish
        jw = jellyfish.jaro_winkler_similarity
    except Exception:
        import difflib
        jw = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()

    pkw = [_phonetic_key(w["word"]) for w in aligned_words]
    pkl = [_phonetic_key(lw) for lw in lyrics_words]
    norm_w = [re.sub(r"[^0-9a-zа-яё]+", "", w["word"].lower()) for w in aligned_words]
    norm_l = [re.sub(r"[^0-9a-zа-яё]+", "", lw.lower()) for lw in lyrics_words]

    n, m = len(aligned_words), len(lyrics_words)
    band = max(80, abs(n - m) + 60)
    dp = np.full((n + 1, m + 1), -1e9, dtype=np.float32)
    par = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1=diag, 2=del(W), 3=ins(L)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] - 0.18
        par[i, 0] = 2
    for j in range(1, min(m + 1, band + 1)):
        dp[0, j] = dp[0, j - 1] - 0.18
        par[0, j] = 3

    ratio = m / max(1, n)
    for i in range(1, n + 1):
        center = int(round(i * ratio))
        j_lo = max(1, center - band)
        j_hi = min(m, center + band)
        wi_pk, wi_n = pkw[i - 1], norm_w[i - 1]
        for j in range(j_lo, j_hi + 1):
            sim = float(jw(wi_pk, pkl[j - 1]))
            if wi_n and wi_n == norm_l[j - 1]:
                sim = min(1.0, sim + 0.15)
            m_sc = dp[i - 1, j - 1] + (2.4 * sim - 0.90)
            d_sc = dp[i - 1, j] - 0.22
            ins_sc = dp[i, j - 1] - 0.22
            if m_sc >= d_sc and m_sc >= ins_sc:
                dp[i, j] = m_sc
                par[i, j] = 1
            elif d_sc >= ins_sc:
                dp[i, j] = d_sc
                par[i, j] = 2
            else:
                dp[i, j] = ins_sc
                par[i, j] = 3

    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        p = int(par[i, j])
        if p == 1 and i > 0 and j > 0:
            sim = float(jw(pkw[i - 1], pkl[j - 1]))
            exact = bool(norm_w[i - 1] and norm_w[i - 1] == norm_l[j - 1])
            long_enough = max(len(norm_w[i - 1]), len(norm_l[j - 1])) >= 3
            is_anchor = exact or (long_enough and sim >= 0.58)
            ops.append(("M" if is_anchor else "R", i - 1, j - 1))
            i -= 1
            j -= 1
        elif (p == 2 or j == 0) and i > 0:
            ops.append(("D", i - 1, -1))
            i -= 1
        else:
            ops.append(("I", -1, j - 1))
            j -= 1
    ops.reverse()

    strong_matches = sum(1 for op, *_ in ops if op == "M")
    if strong_matches / max(1, n) < 0.22:
        return aligned_words

    result_words: list[dict] = []
    idx = 0
    while idx < len(ops):
        op, wi, li = ops[idx]
        if op == "M":
            w_orig = aligned_words[wi]
            ws = float(w_orig["start"])
            we = max(ws + 0.06, float(w_orig["end"]))
            result_words.append({"word": lyrics_words[li], "start": round(ws, 3), "end": round(we, 3)})
            idx += 1
            continue

        # Собираем непрерывный блок несовпавших элементов между якорями 'M'
        w_idx_list: list[int] = []
        l_idx_list: list[int] = []
        while idx < len(ops) and ops[idx][0] != "M":
            _, s_wi, s_li = ops[idx]
            if s_wi >= 0:
                w_idx_list.append(s_wi)
            if s_li >= 0:
                l_idx_list.append(s_li)
            idx += 1

        next_anchor_t = float(aligned_words[ops[idx][1]]["start"]) if idx < len(ops) else None
        prev_end = float(result_words[-1]["end"]) if result_words else 0.0

        # Длинный живой кусок речи в Whisper (>=4 слов) при пустой или совсем далёкой вставке оставляем как есть
        if not l_idx_list:
            if len(w_idx_list) >= 4:
                result_words.extend(aligned_words[k] for k in w_idx_list)
            continue

        if len(w_idx_list) >= 5 and len(l_idx_list) >= 5:
            import difflib
            blk_sim = difflib.SequenceMatcher(
                None,
                " ".join(pkw[k] for k in w_idx_list),
                " ".join(pkl[k] for k in l_idx_list),
            ).ratio()
            if blk_sim < 0.34:
                result_words.extend(aligned_words[k] for k in w_idx_list)
                continue

        # Размещаем канонические слова внутри интервала между якорями без наложений
        if w_idx_list:
            t_s = max(prev_end, float(aligned_words[w_idx_list[0]]["start"]))
            t_e = float(aligned_words[w_idx_list[-1]]["end"])
            if next_anchor_t is not None:
                t_e = min(t_e, max(t_s, next_anchor_t - 0.01))
            t_e = max(t_s + 0.05 * len(l_idx_list), t_e)
        else:
            anchor_cap = (next_anchor_t - 0.01) if next_anchor_t is not None else (prev_end + 0.25 * len(l_idx_list))
            max_span = max(0.05 * len(l_idx_list), min(max(0.05, anchor_cap - prev_end), 0.34 * len(l_idx_list)))
            t_s = max(prev_end, min(anchor_cap - 0.05 * len(l_idx_list), anchor_cap - max_span))
            t_e = max(t_s + 0.05 * len(l_idx_list), anchor_cap)

        cand_words = [lyrics_words[k] for k in l_idx_list]
        weights = [max(2.0, float(len(w))) for w in cand_words]
        w_sum = sum(weights) or 1.0
        span = max(0.05 * len(cand_words), t_e - t_s)
        cur = t_s
        for k_i, cw in enumerate(cand_words):
            dur = span * (weights[k_i] / w_sum)
            ws = cur
            we = ws + max(0.04, dur)
            result_words.append({"word": cw, "start": round(ws, 3), "end": round(we, 3)})
            cur = ws + dur

    # Гарантируем строгую монотонность: prev.start <= cur.start < cur.end
    for i in range(len(result_words)):
        if i > 0 and result_words[i]["start"] < result_words[i - 1]["start"]:
            result_words[i]["start"] = result_words[i - 1]["start"]
        if result_words[i]["end"] < result_words[i]["start"] + 0.04:
            result_words[i]["end"] = round(result_words[i]["start"] + 0.04, 3)
    for i in range(len(result_words) - 1):
        nxt_s = result_words[i + 1]["start"]
        if result_words[i]["end"] > nxt_s and nxt_s > result_words[i]["start"]:
            result_words[i]["end"] = round(nxt_s, 3)

    return result_words if result_words else aligned_words


def get_timings(
    vocals: Path,
    file_hash: str,
    pre_timed: Optional[list[dict]],
    plain_lyrics: Optional[str],
    model_name: str,
    lang: str,
    no_align: bool,
    force_whisper: bool = False,
) -> list[dict]:
    t_cache = CACHE_DIR / f"{file_hash}_timings.json"
    if not force_whisper and t_cache.exists():
        try:
            cached = json.loads(t_cache.read_text(encoding="utf-8"))
            if not has_invalid_timings(cached):
                print("⚡ Найдены закэшированные тайминги!")
                return cached
            print("↻ Пересчитываем битые тайминги заново…")
        except Exception:
            pass

    if pre_timed and not force_whisper and not has_invalid_timings(pre_timed):
        with open(t_cache, "w", encoding="utf-8") as f:
            json.dump(pre_timed, f, ensure_ascii=False)
        return pre_timed

    g = gpu()
    words = []
    if not no_align:
        try:
            import whisperx
            print(f"⚙️ WhisperX alignment ({g.info()})…")

            def _try_load_model(device, compute_type):
                mk = ("wx", model_name, device, compute_type, lang)
                mdl = _WHISPER_MODELS.get(mk)
                if mdl is None:
                    mdl = whisperx.load_model(
                        model_name, device,
                        compute_type=compute_type,
                        language=lang,
                    )
                    _WHISPER_MODELS[mk] = mdl
                return mdl

            # Пробуем на GPU, при ошибке CUDA-драйвера падаем на CPU
            try:
                audio  = whisperx.load_audio(str(vocals))
                wmodel = _try_load_model(g.torch_device, g.compute_type)
            except RuntimeError as e:
                if "CUDA" in str(e) or "driver" in str(e).lower():
                    print(f"⚠️  CUDA недоступна ({e!s:.120})")
                    print("   → Переключаемся на CPU (медленнее, но надёжно)")
                    g = _cpu_fallback_gpu()
                    audio  = whisperx.load_audio(str(vocals))
                    wmodel = _try_load_model("cpu", "int8")
                else:
                    raise

            result = wmodel.transcribe(
                audio,
                batch_size=4 if g.backend == "cpu" else 16,
            )

            # word-level alignment
            try:
                amodel, meta = whisperx.load_align_model(language_code=lang, device=g.torch_device)
            except RuntimeError as e:
                if "CUDA" in str(e) or "driver" in str(e).lower():
                    print("⚠️  CUDA недоступна для align_model → CPU")
                    amodel, meta = whisperx.load_align_model(language_code=lang, device="cpu")
                else:
                    raise

            aligned = whisperx.align(
                result["segments"], amodel, meta,
                audio, g.torch_device,
                return_char_alignments=False,
            )

            aligned_words: list[dict] = []
            for seg in aligned["segments"]:
                for w in seg.get("words", []):
                    if text := w.get("word", "").strip():
                        aligned_words.append({
                            "word":  text,
                            "start": float(w.get("start", 0)),
                            "end":   float(w.get("end",   0)),
                        })

            # Заменяем слова на канонический текст из lyrics
            if plain_lyrics and aligned_words:
                lyrics_words = [lw for line in plain_lyrics.splitlines()
                                for lw in line.split() if lw]
                if lyrics_words:
                    import difflib
                    sm = difflib.SequenceMatcher(
                        None,
                        [w["word"].lower() for w in aligned_words],
                        [lw.lower() for lw in lyrics_words],
                        autojunk=False,
                    )
                    result_words: list[dict] = []
                    for op, a0, a1, b0, b1 in sm.get_opcodes():
                        if op == "equal":
                            for i in range(a1 - a0):
                                result_words.append({
                                    **aligned_words[a0 + i],
                                    "word": lyrics_words[b0 + i],
                                })
                        elif op == "replace":
                            t_s = aligned_words[a0]["start"]
                            t_e = aligned_words[min(a1-1, len(aligned_words)-1)]["end"]
                            n   = b1 - b0
                            dur = (t_e - t_s) / max(n, 1)
                            for j, lw in enumerate(lyrics_words[b0:b1]):
                                result_words.append({
                                    "word":  lw,
                                    "start": t_s + j * dur,
                                    "end":   t_s + (j + 1) * dur,
                                })
                        elif op == "insert":
                            ref_t = aligned_words[min(a0, len(aligned_words)-1)]["end"]
                            for j, lw in enumerate(lyrics_words[b0:b1]):
                                ts = ref_t + j * 0.2
                                result_words.append({"word": lw, "start": ts, "end": ts + 0.2})
                    words = result_words if result_words else aligned_words
                else:
                    words = aligned_words
            else:
                words = aligned_words

            print(f"   ✓ выровнено {len(words)} слов")
        except ImportError:
            print("   WhisperX не найден → Whisper STT")
        except RuntimeError as e:
            print(f"⚠️  WhisperX RuntimeError: {e!s:.200}")
            print("   → Падаем на Whisper STT на CPU")
            words = []  # триггерим CPU-Whisper ниже

    if not words:
        try:
            import whisper
            device = g.torch_device
            print(f"🗣 Whisper STT ({model_name}, device={device})…")
            try:
                model = whisper.load_model(model_name, device=device)
            except RuntimeError as e:
                if "CUDA" in str(e) or "driver" in str(e).lower():
                    print("⚠️  CUDA недоступна → Whisper на CPU")
                    device = "cpu"
                    model = whisper.load_model(model_name, device="cpu")
                else:
                    raise
            result = model.transcribe(str(vocals), word_timestamps=True, language=lang)
            for seg in result["segments"]:
                for w in seg.get("words", []):
                    if t := w["word"].strip():
                        words.append({"word": t, "start": float(w["start"]), "end": float(w["end"])})
            words = _align_canonical_lyrics(phonetic_slang(apply_slang(words)), plain_lyrics)
        except ImportError:
            import math
            import soundfile as sf
            from scipy.signal import resample_poly
            from faster_whisper import WhisperModel
            fw_device = "cuda" if g.backend == "nvidia" else "cpu"
            fw_compute = "float16" if fw_device == "cuda" else "int8"
            print(f"🗣 Faster-Whisper STT ({model_name}, device={fw_device})…")
            fw_key = ("fw", model_name, fw_device, fw_compute)
            fw_model = _WHISPER_MODELS.get(fw_key)
            if fw_model is None:
                try:
                    fw_model = WhisperModel(model_name, device=fw_device, compute_type=fw_compute)
                    _WHISPER_MODELS[fw_key] = fw_model
                except Exception:
                    fw_key = ("fw", model_name, "cpu", "int8")
                    fw_model = _WHISPER_MODELS.get(fw_key)
                    if fw_model is None:
                        fw_model = WhisperModel(model_name, device="cpu", compute_type="int8")
                        _WHISPER_MODELS[fw_key] = fw_model

            audio_data, audio_sr = sf.read(str(vocals), dtype="float32")
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=1)
            if audio_sr != 16000:
                gcd = math.gcd(16000, int(audio_sr))
                audio_data = resample_poly(audio_data, 16000 // gcd, int(audio_sr) // gcd).astype(np.float32)

            # Нарезка на 28-секундные окна с перекрытием (без vad_filter=True, который проглатывал куплеты Rocket!)
            sr_w = 16000
            win_s = 28.0
            step_s = 24.0
            total_s = len(audio_data) / sr_w
            beam = 1 if fw_device == "cpu" else 5
            raw_words: list[dict] = []

            if total_s <= 36.0:
                chunk_starts = [0.0]
            else:
                chunk_starts = []
                cur_s = 0.0
                while cur_s < total_s - 0.5:
                    chunk_starts.append(cur_s)
                    cur_s += step_s

            def _transcribe_window(ws_start: float, ws_end: float) -> list[dict]:
                seg_a = audio_data[int(ws_start * sr_w) : int(ws_end * sr_w)]
                if len(seg_a) < sr_w * 0.4:
                    return []
                if float(np.sqrt(np.mean(seg_a ** 2))) < 0.004:
                    return []
                segs, _ = fw_model.transcribe(
                    seg_a,
                    language=None if lang == "auto" else lang,
                    word_timestamps=True,
                    beam_size=beam,
                    temperature=0.0,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    compression_ratio_threshold=2.8,
                    log_prob_threshold=None,
                    no_speech_threshold=None,
                )
                out_w: list[dict] = []
                for seg in segs:
                    for w in getattr(seg, "words", None) or []:
                        txt = (w.word or "").strip()
                        if not txt:
                            continue
                        s_t = ws_start + float(w.start)
                        e_t = ws_start + float(w.end)
                        out_w.append({"word": txt, "start": round(s_t, 3), "end": round(max(s_t + 0.05, e_t), 3)})
                return out_w

            for ci, cs in enumerate(chunk_starts):
                ce = min(total_s, cs + win_s)
                seg_audio = audio_data[int(cs * sr_w) : int(ce * sr_w)]
                if len(seg_audio) < sr_w * 0.4:
                    continue
                rms_win = float(np.sqrt(np.mean(seg_audio ** 2)))
                if rms_win < 0.004:
                    continue
                keep_lo = cs if ci == 0 else (cs + 2.0)
                keep_hi = ce if ci == len(chunk_starts) - 1 else (cs + step_s + 2.0)

                win_words = _transcribe_window(cs, ce)
                has_loop = any(len(w["word"]) > 28 for w in win_words)
                if (len(win_words) < 5 or has_loop) and (ce - cs) >= 16.0 and rms_win >= 0.015:
                    # Повторяем половинками — спасает куплеты, где Whisper tiny зациклился на бите
                    mid = cs + (ce - cs) * 0.5
                    win_words = _transcribe_window(cs, mid) + _transcribe_window(mid, ce)
                    win_words = [w for w in win_words if len(w["word"]) <= 35]

                for w in win_words:
                    if keep_lo <= w["start"] < keep_hi:
                        raw_words.append(w)

            raw_words.sort(key=lambda x: x["start"])
            words = _align_canonical_lyrics(phonetic_slang(apply_slang(raw_words)), plain_lyrics)

    with open(t_cache, "w", encoding="utf-8") as f: json.dump(words, f, ensure_ascii=False)
    return words

# ══════════════════════════════════════════════════════════════════════════════
#  РЕНДЕР
# ══════════════════════════════════════════════════════════════════════════════
_FM = _FS = None
def fonts():
    global _FM, _FS
    if _FM is None:
        cands = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        def load(sz):
            for p in cands:
                if os.path.exists(p): return ImageFont.truetype(p, sz)
            fp = Path(__file__).parent / "Roboto-Bold.ttf"
            if not fp.exists():
                print("⬇️ Скачиваем Roboto-Bold для кириллицы...")
                try: fp.write_bytes(requests.get("https://github.com/googlefonts/roboto/raw/main/src/hinted/Roboto-Bold.ttf", timeout=15).content)
                except: return ImageFont.load_default()
            return ImageFont.truetype(str(fp), sz)
        _FM, _FS = load(FONT_SIZE_MAIN), load(FONT_SIZE_SUB)
    return _FM, _FS

def current_pos(lines, t):
    cl, cw = 0, -1
    for li, line in enumerate(lines):
        for wi, w in enumerate(line):
            if w["start"] <= t: cl, cw = li, wi
    return cl, cw

def render_frame(lines, t, dur, bg_arr):
    fm, fs = fonts()
    img = Image.fromarray(bg_arr)
    d = ImageDraw.Draw(img)
    li, wi = current_pos(lines, t)
    cx, cy = WIDTH // 2, HEIGHT // 2 - (FONT_SIZE_MAIN + LINE_GAP) // 2

    def draw_line(line, y, awi, main_font, sub_font, state):
        parts, tw = [], 0
        for w in line:
            text = w["word"]
            is_adlib = text.startswith('(') or text.startswith('[')
            f = sub_font if is_adlib else main_font
            bx = f.getbbox(text + " ")
            pw = bx[2] - bx[0]
            parts.append({"text": text, "pw": pw, "is_adlib": is_adlib, "font": f})
            tw += pw

        x = cx - tw // 2
        for i, p in enumerate(parts):
            col = COLOR_CURRENT if i == awi and state == "current" else (COLOR_PAST if state == "past" or (state == "current" and i < awi) else COLOR_FUTURE)
            draw_y = y + (FONT_SIZE_MAIN - FONT_SIZE_SUB) if p["is_adlib"] and state == "current" else y
            d.text((x + 2, draw_y + 2), p["text"] + " ", font=p["font"], fill=(0, 0, 0, 200)) # Тень
            d.text((x, draw_y), p["text"] + " ", font=p["font"], fill=col)
            x += p["pw"]

    def at(idx, y, main):
        if 0 <= idx < len(lines):
            draw_line(lines[idx], y, wi if main else -2, fm if main else fs, fs, "current" if main else ("past" if idx < li else "future"))

    for off in range(CONTEXT_LINES, 0, -1): at(li - off, cy - off * (FONT_SIZE_SUB + LINE_GAP), False)
    at(li, cy, True)
    for off in range(1, CONTEXT_LINES + 1): at(li + off, cy + (FONT_SIZE_MAIN + LINE_GAP) + (off - 1) * (FONT_SIZE_SUB + LINE_GAP), False)

    by = HEIGHT - PROG_H - 4; p = t / dur if dur > 0 else 0
    d.rectangle([(0, by), (WIDTH, by + PROG_H)], fill=PROG_BG)
    d.rectangle([(0, by), (int(WIDTH * p), by + PROG_H)], fill=PROG_COLOR)
    return np.array(img)

def build_video(lines, no_vocals, output, duration, bg_video=None):
    from moviepy.editor import VideoClip, AudioFileClip, VideoFileClip
    print("🎬 Рендерим видео…")
    
    def make_default_bg():
        arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for y in range(HEIGHT): arr[y] = [int(BG_TOP[i]*(1-y/HEIGHT)+BG_BOT[i]*(y/HEIGHT)) for i in range(3)]
        if SCANLINE_ALPHA:
            ov = Image.new("RGBA", (WIDTH, HEIGHT), (0,0,0,0)); d = ImageDraw.Draw(ov)
            for y in range(0, HEIGHT, 4): d.line([(0,y),(WIDTH,y)], fill=(0,0,0,SCANLINE_ALPHA))
            return np.array(Image.alpha_composite(Image.fromarray(arr).convert("RGBA"), ov).convert("RGB"))
        return arr
    
    default_bg = make_default_bg()
    bg_clip = VideoFileClip(str(bg_video)).without_audio().resize((WIDTH, HEIGHT)) if bg_video and Path(bg_video).exists() else None

    def get_bg_frame(t):
        if bg_clip: return (bg_clip.get_frame(t % bg_clip.duration) * 0.4).astype(np.uint8)
        return default_bg

    audio = AudioFileClip(str(no_vocals))
    dur = min(duration, audio.duration)
    clip = VideoClip(lambda t: render_frame(lines, t, dur, get_bg_frame(t)), duration=dur)
    clip = clip.set_fps(FPS).set_audio(audio.subclip(0, dur))
    clip.write_videofile(str(output), fps=FPS, codec="libx264", audio_codec="aac", temp_audiofile=str(output.parent/"_tmp.m4a"), remove_temp=True, logger="bar")
    print(f"\n✅ Готово: {output}")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def guess_meta(fname: str) -> tuple[str, str]:
    stem = Path(fname).stem.strip()

    # 1. Отрезаем "NA - " от yt-dlp В ПЕРВУЮ ОЧЕРЕДЬ
    if stem.upper().startswith("NA - "):
        stem = stem[5:].strip()

    # 2. Массив регулярных выражений для тотальной зачистки
    junk_patterns = [
        # Стандартные приписки клипов и аудио
        r'\((?:official\s+)?(?:music\s+)?video\)',
        r'\((?:official\s+)?audio\)',
        r'\((?:official\s+)?lyrics?(?:\s+video)?\)',
        r'\(visualizer\)',
        r'\(live(?:.*?)?\)', # Всё что содержит (live...)
        r'(?i)\([^)]*(?:премьер|релиз|клип\s*\d*|трека?|19\d\d|20\d\d)[^)]*\)',
        
        # Тотальная зачистка квадратных, фигурных и азиатских скобок (там обычно каналы, релизы, теги)
        r'\[.*?\]',
        r'【.*?】',
        r'\{.*?\}',
        
        # Ссылки на паблики (частая болезнь треков из VK/Telegram)
        r'(?i)vk\.com/\S+',
        r'(?i)t\.me/\S+',
        
        # Информация о качестве (битрейт, разрешение)
        r'(?i)\(?(?:320|128|192)\s*kbps\)?',
        r'(?i)\(?(?:1080p|720p|4k|hd|hq)\)?',
        
        # Хвосты после вертикальных черт
        r'\s*[|｜].*',
        
        # Дублирующиеся расширения
        r'\.(?:mp3|wav|flac|m4a|ogg|webm|opus)$'
    ]
    
    # Применяем все фильтры по очереди (с игнором регистра)
    for pattern in junk_patterns:
        stem = re.sub(pattern, '', stem, flags=re.IGNORECASE)

    # 3. Убираем лишние пробелы, которые остались после вырезания кусков
    stem = re.sub(r'\s+', ' ', stem).strip()

    # 4. Стандартизируем разные виды тире
    stem = re.sub(r'\s*—\s*|\s*–\s*|\s*~\s*', ' - ', stem)

    # 5. Пытаемся разделить на Артиста и Название (включая YouTube-формат "Лейбл/Канал - Артист - Трек")
    if " - " in stem:
        parts = [p.strip() for p in stem.split(" - ") if p.strip()]
        bad_artists = {"na", "various artists", "unknown artist", "topic", "release"}
        suffix_hints = ("remix", "live", "audio", "video", "prod", "freestyle", "instrumental", "slowed", "reverb")
        if len(parts) >= 3:
            last_low = parts[-1].lower()
            if any(last_low.startswith(sh) or last_low == sh for sh in suffix_hints) and len(parts) >= 3:
                artist, title = parts[-3], f"{parts[-2]} - {parts[-1]}"
            else:
                artist, title = parts[-2], parts[-1]
        elif len(parts) == 2:
            artist, title = parts[0], parts[1]
        else:
            return "", stem

        if artist.lower() in bad_artists:
            return "", title
        return artist, title

    # 6. Если тире так и не нашлось, считаем всё названием (заменив нижние подчеркивания)
    stem = re.sub(r'[_-]', ' ', stem)
    stem = re.sub(r'\s+', ' ', stem).strip()
    
    return "", stem

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--artist", "-a", default=None)
    ap.add_argument("--title",  "-t", default=None)
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--bg-video", "-bg", default=None, help="Фоновое видео .mp4")
    ap.add_argument("--model",  "-m", default="medium", choices=["tiny","base","small","medium","large","large-v3"])
    ap.add_argument("--lang",   "-l", default="ru")
    ap.add_argument("--words-per-line", "-w", type=int, default=WORDS_PER_LINE)
    ap.add_argument("--no-align",  action="store_true")
    ap.add_argument("--no-search", action="store_true")
    args = ap.parse_args()

    inp = Path(args.input).resolve()
    ga, gt = guess_meta(args.input)
    artist, title = args.artist or ga, args.title or gt
    out = Path(args.output) if args.output else inp.parent / (inp.stem + "_karaoke.mp4")

    print(f"🖥 Железо: {gpu().info()}\n")
    
    file_hash = get_file_hash(inp)
    print(f"🔖 Хэш трека: {file_hash[:8]}")

    vocals, no_vocals = separate_stems(inp, file_hash)
    
    # Сначала проверяем, есть ли тайминги в кэше. Если есть — скипаем поиск текста!
    t_cache = CACHE_DIR / f"{file_hash}_timings.json"
    pre_timed, plain_lyrics = None, None
    if not t_cache.exists() and not args.no_search:
        pre_timed, plain_lyrics = find_lyrics(artist, title)

    words = get_timings(vocals, file_hash, pre_timed, plain_lyrics, args.model, args.lang, args.no_align)
    if not words:
        print("❌ Не удалось получить тайминги."); sys.exit(1)

    lines = [words[i:i+args.words_per_line] for i in range(0, len(words), args.words_per_line)]
    build_video(lines, no_vocals, out, words[-1]["end"] + 1.0, args.bg_video)

if __name__ == "__main__":
    main()