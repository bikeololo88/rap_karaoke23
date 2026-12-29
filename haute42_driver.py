"""
haute42_driver.py — Высокочастотный неблокирующий драйвер Haute42 T13 для ритм-игры.

Работает со штатной прошивкой Haute42 T13 Rust / MicroPython по USB Serial (115200 baud):
- Поллинг активных кнопок (~200 Гц, ~2 мс на цикл) с подавлением дребезга
- Праздничная новогодняя LED-гирлянда в меню и динамическая подсветка нот/попаданий в игре
- Вывод статуса и комбо на встроенный OLED 128x32 (строго вне окон попадания в бит)
- Поддержка пресетов раскладки и быстрой интерактивной калибровки любых 4 кнопок
"""

from __future__ import annotations

import json
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

_IS_WIN = sys.platform == "win32"
if not _IS_WIN:
    import fcntl
    import select
else:
    import ctypes

import serial
import serial.tools.list_ports

from beat_engine import LANE_COLORS_RGB, LANES


COGTEST_MAPPING_PATH = (
    Path.home()
    / "Downloads"
    / "hauteef"
    / "haute42-cognitive-tests"
    / "data"
    / "controller_mapping.json"
)
GAME_MAPPING_FILE = Path.home() / ".cache" / "rap_karaoke" / "haute42_game_mapping.json"

PRESETS: dict[str, dict] = {
    "top_row": {
        "label": "★ 4 верхних кнопки (по умолч.: 4, 5, 6, 7)",
        "lanes": [4, 5, 6, 7],
    },
    "bot_row": {
        "label": "Правая рука — нижний ряд (8, 9, 10, 11)",
        "lanes": [8, 9, 10, 11],
    },
    "dpad": {
        "label": "Крестовина слева (D-Pad: 0, 1, 12, 2)",
        "lanes": [0, 1, 12, 2],  # LEFT, DOWN, UP, RIGHT
    },
    "diamond": {
        "label": "Правая рука — крест/ромб (4, 9, 5, 6)",
        "lanes": [4, 9, 5, 6],
    },
}

DEFAULT_LANES = [4, 5, 6, 7]  # 4 верхние кнопки хитбокса Haute42 T13 (слева направо)
DEFAULT_GAMEPAD_LANES = [2, 3, 5, 4]  # X, Y, RB, LB — 4 верхние кнопки стокового GP2040-CE (XInput)
DEFAULT_GAMEPAD_OD = 0  # A / нижняя кнопка (либо D-Up / любая через калибровку)

GAMEPAD_PRESETS: dict[str, dict] = {
    "gp_top_row": {
        "label": "★ 4 верхних кнопки (X, Y, RB, LB)",
        "lanes": [2, 3, 5, 4],
    },
    "gp_dpad": {
        "label": "Крестовина (D-Pad: ←, ↓, ↑, →)",
        "lanes": [112, 115, 114, 113],
    },
    "gp_face": {
        "label": "Лицевые (X, A, Y, B)",
        "lanes": [2, 0, 3, 1],
    },
}

_XINPUT_BTN_NAMES = {
    0: "A", 1: "B", 2: "X", 3: "Y",
    4: "LB", 5: "RB", 6: "Back", 7: "Start",
    8: "Guide", 9: "LS", 10: "RS",
    112: "D←", 113: "D→", 114: "D↑", 115: "D↓",
}

_JS_EVENT_FMT = "<IhBB"  # time_ms(u32), value(i16), type(u8), number(u8)
_JS_EVENT_SIZE = struct.calcsize(_JS_EVENT_FMT)
_JS_EVENT_BUTTON = 0x01
_JS_EVENT_AXIS = 0x02
_JS_EVENT_INIT = 0x80


def _axis_btn_code(axis_num: int, positive: bool) -> int:
    return 100 + int(axis_num) * 2 + (1 if positive else 0)


def format_btn_label(btn: int, backend: str = "serial") -> str:
    if backend == "gamepad":
        if btn in _XINPUT_BTN_NAMES:
            return _XINPUT_BTN_NAMES[btn]
        if btn >= 100:
            ax = (btn - 100) // 2
            sign = "+" if (btn - 100) % 2 == 1 else "-"
            return f"A{ax}{sign}"
        return f"B{btn}"
    return f"#{btn}"


# ── Windows XInput (стоковый GP2040-CE / Xbox 360 через встроенную xinput1_4.dll) ──
_XINPUT_BIT_TO_CODE = (
    (0x1000, 0),    # A
    (0x2000, 1),    # B
    (0x4000, 2),    # X
    (0x8000, 3),    # Y
    (0x0100, 4),    # LB
    (0x0200, 5),    # RB
    (0x0020, 6),    # Back
    (0x0010, 7),    # Start
    (0x0040, 9),    # LS
    (0x0080, 10),   # RS
    (0x0004, 112),  # D-Left
    (0x0008, 113),  # D-Right
    (0x0001, 114),  # D-Up
    (0x0002, 115),  # D-Down
)


def _load_xinput_dll():
    if not _IS_WIN:
        return None
    for dll_name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
        try:
            return ctypes.WinDLL(dll_name)
        except Exception:
            continue
    return None


def _xinput_make_state_cls():
    class _XInputGamepad(ctypes.Structure):
        _fields_ = [
            ("wButtons", ctypes.c_ushort),
            ("bLeftTrigger", ctypes.c_ubyte),
            ("bRightTrigger", ctypes.c_ubyte),
            ("sThumbLX", ctypes.c_short),
            ("sThumbLY", ctypes.c_short),
            ("sThumbRX", ctypes.c_short),
            ("sThumbRY", ctypes.c_short),
        ]

    class _XInputState(ctypes.Structure):
        _fields_ = [
            ("dwPacketNumber", ctypes.c_uint),
            ("Gamepad", _XInputGamepad),
        ]

    return _XInputState


def _xinput_buttons_set(buttons_mask: int) -> set[int]:
    out: set[int] = set()
    for bit, code in _XINPUT_BIT_TO_CODE:
        if buttons_mask & bit:
            out.add(code)
    return out


def _read_js_name(fd: int) -> str:
    if _IS_WIN:
        return ""
    try:
        buf = bytearray(128)
        # JSIOCGNAME(len) = _IOC(_IOC_READ, 'j', 0x13, len)
        req = (2 << 30) | (len(buf) << 16) | (ord("j") << 8) | 0x13
        fcntl.ioctl(fd, req, buf)
        return buf.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _read_js_counts(fd: int) -> tuple[int, int]:
    if _IS_WIN:
        return 0, 0
    try:
        b = bytearray(1)
        a = bytearray(1)
        fcntl.ioctl(fd, (2 << 30) | (1 << 16) | (ord("j") << 8) | 0x12, b)  # JSIOCGBUTTONS
        fcntl.ioctl(fd, (2 << 30) | (1 << 16) | (ord("j") << 8) | 0x11, a)  # JSIOCGAXES
        return int(b[0]), int(a[0])
    except Exception:
        return 0, 0


def load_game_mapping() -> list[int]:
    """Загружает раскладку 4 кнопок [lane0, lane1, lane2, lane3] для кастомной Serial-прошивки."""
    if GAME_MAPPING_FILE.exists():
        try:
            data = json.loads(GAME_MAPPING_FILE.read_text(encoding="utf-8"))
            lanes = data.get("lanes")
            if isinstance(lanes, list) and len(lanes) == 4 and len(set(lanes)) == 4 and all(isinstance(x, int) and 0 <= x < 13 for x in lanes):
                return lanes
        except Exception:
            pass
    return list(DEFAULT_LANES)


def load_overdrive_button(lane_buttons: list[int]) -> int:
    """Загружает 5-ю кнопку (Овердрайв / Star Power) для кастомной Serial-прошивки."""
    if GAME_MAPPING_FILE.exists():
        try:
            data = json.loads(GAME_MAPPING_FILE.read_text(encoding="utf-8"))
            od = int(data.get("overdrive_btn", -1))
            if 0 <= od < 13 and od not in lane_buttons:
                return od
        except Exception:
            pass
    for cand in (12, 3, 11, 8, 9, 10, 0, 1, 2, 4, 5, 6, 7):
        if cand not in lane_buttons:
            return cand
    return 12


def load_gamepad_mapping() -> list[int]:
    """Загружает раскладку 4 кнопок для стокового Haute42 (GP2040-CE / USB Gamepad)."""
    if GAME_MAPPING_FILE.exists():
        try:
            data = json.loads(GAME_MAPPING_FILE.read_text(encoding="utf-8"))
            lanes = data.get("gamepad_lanes")
            if isinstance(lanes, list) and len(lanes) == 4 and len(set(lanes)) == 4 and all(isinstance(x, int) and 0 <= x < 200 for x in lanes):
                return lanes
        except Exception:
            pass
    return list(DEFAULT_GAMEPAD_LANES)


def load_gamepad_overdrive_button(lane_buttons: list[int]) -> int:
    if GAME_MAPPING_FILE.exists():
        try:
            data = json.loads(GAME_MAPPING_FILE.read_text(encoding="utf-8"))
            od = int(data.get("gamepad_overdrive_btn", -1))
            if 0 <= od < 200 and od not in lane_buttons:
                return od
        except Exception:
            pass
    for cand in (DEFAULT_GAMEPAD_OD, 1, 114, 6, 7, 105, 111):
        if cand not in lane_buttons:
            return cand
    return 0


def save_game_mapping(lanes: list[int], overdrive_btn: Optional[int] = None, backend: str = "serial") -> None:
    GAME_MAPPING_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {}
    if GAME_MAPPING_FILE.exists():
        try:
            old = json.loads(GAME_MAPPING_FILE.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                payload.update(old)
        except Exception:
            pass
    lk = "gamepad_lanes" if backend == "gamepad" else "lanes"
    ok = "gamepad_overdrive_btn" if backend == "gamepad" else "overdrive_btn"
    payload[lk] = [int(x) for x in lanes]
    if overdrive_btn is not None:
        payload[ok] = int(overdrive_btn)
    GAME_MAPPING_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class Haute42Controller:
    """Потокобезопасный менеджер Haute42 T13 для меню и ритм-игры."""

    NUM_LEDS = 13

    def __init__(self, global_brightness: int = 65):
        self.global_brightness = max(10, min(100, global_brightness))
        self.lane_buttons: list[int] = load_game_mapping()  # [LEFT, DOWN, UP, RIGHT]
        self.overdrive_button: int = load_overdrive_button(self.lane_buttons)

        self._ser: Optional[serial.Serial] = None
        self._js_fd: Optional[int] = None
        self._xinput_dll = None
        self._xinput_slot: int = -1
        self._xinput_state_cls = None
        self._io_lock = threading.Lock()
        self.backend = "serial"  # "serial" (кастомная прошивка) | "gamepad" (стоковый GP2040-CE / USB / XInput)
        self.connected = False
        self.device_info = ""
        self.port_name = ""

        # Очередь событий нажатия И отпускания: (lane_idx, perf_counter_ts, is_down)
        self.events: queue.SimpleQueue[tuple[int, float, bool]] = queue.SimpleQueue()
        self.overdrive_events: queue.SimpleQueue[float] = queue.SimpleQueue()
        self._pressed_lanes = [False, False, False, False]
        self._od_pressed = False
        self._last_press_ts = [0.0, 0.0, 0.0, 0.0]
        self._holding_lanes = [False, False, False, False]
        self._overdrive_active = False
        self._od_step = 0

        # Состояние для фонового цикла
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._mode = "idle"  # "idle" | "game" | "paused"
        self._led_targets: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * self.NUM_LEDS
        self._led_sent: list[tuple[int, int, int, int]] = [(-1, -1, -1, -1)] * self.NUM_LEDS
        self._led_flash_until: list[float] = [0.0] * self.NUM_LEDS
        self._led_flash_color: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * self.NUM_LEDS
        self._global_flash_until = 0.0
        self._global_flash_color = (0, 0, 0, 0)

        self._pending_oled: Optional[tuple[str, str, str]] = None
        self._last_oled_ts = 0.0
        self._oled_guard_fn: Optional[Callable[[], bool]] = None

        self._idle_step = 0
        self._last_idle_ts = 0.0

    # ── Подключение ──────────────────────────────────────────────────────────
    @staticmethod
    def find_port() -> Optional[str]:
        ports = list(serial.tools.list_ports.comports())
        for port in ports:
            hwid = (port.hwid or "").upper()
            desc = (port.description or "").upper()
            if (
                (port.vid and port.vid in (0x2E8A, 0xC0DE, 0x11FF))
                or any(v in hwid for v in ("C0DE:CAFE", "2E8A:", "11FF:"))
                or "HAUTE42" in desc
                or "ACM" in (port.device or "").upper()
            ):
                return port.device
        for port in ports:
            try:
                with serial.Serial(port.device, 115200, timeout=0.25) as ser:
                    ser.dtr = True
                    ser.rts = True
                    time.sleep(0.04)
                    ser.reset_input_buffer()
                    ser.write(b"PING\n")
                    if "PONG" in ser.readline().decode(errors="ignore"):
                        return port.device
            except Exception:
                pass
        return None

    @staticmethod
    def find_gamepad() -> Optional[tuple[str, str]]:
        """Ищет стоковый Haute42 (GP2040-CE) или USB-геймпад (Linux /dev/input/js* или Windows XInput)."""
        if _IS_WIN:
            dll = _load_xinput_dll()
            if dll is None:
                return None
            state_cls = _xinput_make_state_cls()
            st = state_cls()
            for slot in range(4):
                try:
                    if dll.XInputGetState(slot, ctypes.byref(st)) == 0:
                        return f"xinput:{slot}", f"XInput Controller #{slot + 1}"
                except Exception:
                    continue
            return None

        inp = Path("/dev/input")
        if not inp.exists():
            return None
        preferred_kw = (
            "haute", "cosmox", "gp2040", "hitbox", "fighting", "arcade",
            "x-box", "xbox", "playstation", "dualshock", "dualsense", "hori", "switch", "pro controller",
        )
        cands: list[tuple[int, str, str]] = []
        for p in sorted(inp.glob("js*")):
            try:
                fd = os.open(str(p), os.O_RDONLY | os.O_NONBLOCK)
            except Exception:
                continue
            try:
                name = _read_js_name(fd) or p.name
                n_btn, n_ax = _read_js_counts(fd)
            finally:
                os.close(fd)
            if n_btn <= 0 and n_ax <= 0:
                continue
            low = name.lower()
            prio = 0 if any(k in low for k in preferred_kw) else 1
            cands.append((prio, str(p), name))
        if not cands:
            return None
        cands.sort(key=lambda x: (x[0], x[1]))
        return cands[0][1], cands[0][2]

    def format_button(self, btn: int) -> str:
        return format_btn_label(btn, self.backend)

    def connect(self) -> bool:
        self.disconnect()
        # 1. Кастомная Serial-прошивка Haute42 T13 Rust / MicroPython (с LED и OLED)
        port = self.find_port()
        if port:
            try:
                ser = serial.Serial(port, 115200, timeout=0.25, write_timeout=0.25)
                ser.dtr = True
                ser.rts = True
                time.sleep(0.05)
                ser.reset_input_buffer()
                ser.write(b"PING\n")
                ser.flush()
                pong = False
                for _ in range(4):
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if "PONG" in line:
                        pong = True
                        break
                if pong:
                    ser.write(b"INFO\n")
                    ser.flush()
                    info = ser.readline().decode("utf-8", errors="ignore").strip()
                    with self._io_lock:
                        self._ser = ser
                        self.backend = "serial"
                        self.lane_buttons = load_game_mapping()
                        self.overdrive_button = load_overdrive_button(self.lane_buttons)
                        self.port_name = port
                        self.device_info = info or "Haute42 T13"
                        self.connected = True
                        self._led_sent = [(-1, -1, -1, -1)] * self.NUM_LEDS
                    self._cmd_no_lock("CLEAR_ALL")
                    self.set_oled_now("S NOVYM GODOM!", "RAP KARAOKE", "HAUTE42 GOTOV")
                    self._start_worker()
                    return True
                ser.close()
            except Exception:
                pass

        # 2. Стоковый Haute42 (GP2040-CE: XInput / DInput / PS4 / Switch) или любой USB-геймпад
        gp = self.find_gamepad()
        if gp:
            dev_path, name = gp
            if _IS_WIN and dev_path.startswith("xinput:"):
                dll = _load_xinput_dll()
                slot = int(dev_path.split(":", 1)[1])
                if dll is not None:
                    with self._io_lock:
                        self._xinput_dll = dll
                        self._xinput_slot = slot
                        self._xinput_state_cls = _xinput_make_state_cls()
                        self.backend = "gamepad"
                        self.lane_buttons = load_gamepad_mapping()
                        self.overdrive_button = load_gamepad_overdrive_button(self.lane_buttons)
                        self.port_name = dev_path
                        self.device_info = f"GP2040/XInput: {name}"
                        self.connected = True
                    self._start_worker()
                    return True
            else:
                try:
                    fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
                    with self._io_lock:
                        self._js_fd = fd
                        self.backend = "gamepad"
                        self.lane_buttons = load_gamepad_mapping()
                        self.overdrive_button = load_gamepad_overdrive_button(self.lane_buttons)
                        self.port_name = dev_path
                        self.device_info = f"GP2040/Gamepad: {name}"
                        self.connected = True
                    self._start_worker()
                    return True
                except Exception:
                    self.disconnect()
        return False

    def disconnect(self) -> None:
        self._stop_worker()
        with self._io_lock:
            ser = self._ser
            self._ser = None
            fd = self._js_fd
            self._js_fd = None
            self._xinput_dll = None
            self._xinput_slot = -1
            self.connected = False
            self.port_name = ""
        if ser is not None:
            try:
                if ser.is_open:
                    ser.write(b"CLEAR_ALL\nOLED_CLEAR\n")
                    ser.flush()
                    ser.close()
            except Exception:
                pass
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass

    def _cmd_no_lock(self, cmd: str) -> str:
        if not self._ser or not self._ser.is_open:
            return ""
        try:
            if self._ser.in_waiting > 0:
                self._ser.reset_input_buffer()
            self._ser.write((cmd + "\n").encode("utf-8"))
            return self._ser.readline().decode("utf-8", errors="ignore").strip()
        except Exception:
            self.connected = False
            return ""

    # ── Управление режимами и анимациями ─────────────────────────────────────
    def set_lane_mapping(self, lanes: list[int], overdrive_btn: Optional[int] = None) -> None:
        max_btn = 200 if self.backend == "gamepad" else 13
        if len(lanes) == 4 and len(set(lanes)) == 4 and all(0 <= x < max_btn for x in lanes):
            self.lane_buttons = list(lanes)
            if overdrive_btn is not None and 0 <= overdrive_btn < max_btn and overdrive_btn not in self.lane_buttons:
                self.overdrive_button = int(overdrive_btn)
            elif self.overdrive_button in self.lane_buttons:
                self.overdrive_button = (
                    load_gamepad_overdrive_button(self.lane_buttons)
                    if self.backend == "gamepad"
                    else load_overdrive_button(self.lane_buttons)
                )
            save_game_mapping(self.lane_buttons, self.overdrive_button, backend=self.backend)
            self._led_sent = [(-1, -1, -1, -1)] * self.NUM_LEDS

    def set_mode(self, mode: str, oled_guard_fn: Optional[Callable[[], bool]] = None) -> None:
        self._mode = mode
        self._oled_guard_fn = oled_guard_fn
        self._pressed_lanes = [False, False, False, False]
        self._holding_lanes = [False, False, False, False]
        self._od_pressed = False
        self._overdrive_active = False
        while not self.events.empty():
            try:
                self.events.get_nowait()
            except Exception:
                break
        while not self.overdrive_events.empty():
            try:
                self.overdrive_events.get_nowait()
            except Exception:
                break
        if mode == "game":
            self._set_base_game_leds()

    def set_hold_lanes(self, holding_lanes: list[bool]) -> None:
        self._holding_lanes = [bool(holding_lanes[i]) if i < len(holding_lanes) else False for i in range(4)]

    def set_overdrive_active(self, active: bool) -> None:
        self._overdrive_active = bool(active)

    def _set_base_game_leds(self) -> None:
        if self.backend != "serial":
            return
        targets = [(0, 0, 0, 0)] * self.NUM_LEDS
        for lane_idx, btn_idx in enumerate(self.lane_buttons):
            r, g, b = LANE_COLORS_RGB[lane_idx]
            targets[btn_idx] = (r, g, b, 20)
        targets[self.overdrive_button] = (255, 205, 30, 30)
        self._led_targets = targets

    def set_lane_approach(self, active_lanes: list[bool] | list[float], od_ready: bool = False) -> None:
        """
        Подсвечивает ТОЛЬКО рабочие кнопки (неиспользуемые всегда выключены).
        active_lanes может быть list[bool] или list[float] 0.0..1.0 (приближение ноты для плавной пульсации).
        """
        if self._mode != "game" or self.backend != "serial":
            return
        targets = [(0, 0, 0, 0)] * self.NUM_LEDS
        pulse_hi = 100 if (int(time.perf_counter() * 12) % 2 == 0) else 65

        if self._overdrive_active:
            self._od_step = (self._od_step + 1) % 64
            pal = ((255, 220, 40), (255, 110, 40), (40, 235, 255), (255, 60, 200))
            for lane_idx, btn_idx in enumerate(self.lane_buttons):
                c = pal[(lane_idx + self._od_step // 2) % len(pal)]
                targets[btn_idx] = (c[0], c[1], c[2], 95)
            targets[self.overdrive_button] = (255, 225, 50, pulse_hi)
            self._led_targets = targets
            return

        for lane_idx, btn_idx in enumerate(self.lane_buttons):
            r, g, b = LANE_COLORS_RGB[lane_idx]
            if self._holding_lanes[lane_idx]:
                targets[btn_idx] = (min(255, r + 55), min(255, g + 55), min(255, b + 55), pulse_hi)
                continue
            raw_v = active_lanes[lane_idx] if lane_idx < len(active_lanes) else 0.0
            prox = (1.0 if raw_v else 0.0) if isinstance(raw_v, bool) else max(0.0, min(1.0, float(raw_v)))
            # 4 ступени яркости: плавная пульсация перед нажатием без флуда по USB 115200 baud
            if prox >= 0.72:
                targets[btn_idx] = (min(255, r + 45), min(255, g + 45), min(255, b + 45), 100)
            elif prox >= 0.38:
                targets[btn_idx] = (r, g, b, 62)
            elif prox > 0.02:
                targets[btn_idx] = (r, g, b, 30)
            else:
                targets[btn_idx] = (r, g, b, 10)

        # Кнопка Overdrive (#12) горит ТОЛЬКО когда реально готова к нажатию!
        if od_ready:
            od_pct = 100 if (int(time.perf_counter() * 8) % 2 == 0) else 45
            targets[self.overdrive_button] = (255, 220, 40, od_pct)
        self._led_targets = targets

    def flash_hit(self, lane_idx: int, perfect: bool = True) -> None:
        if 0 <= lane_idx < 4:
            btn = self.lane_buttons[lane_idx]
            col = (255, 220, 40, 100) if perfect else (30, 255, 110, 95)
            self._led_flash_color[btn] = col
            self._led_flash_until[btn] = time.perf_counter() + 0.14

    def flash_miss(self, lane_idx: Optional[int] = None) -> None:
        # Вспыхиваем ТОЛЬКО ошибочную кнопку (2 USB-команды вместо 26 на все 13 LED — ноль лага при промахах!)
        now = time.perf_counter()
        if lane_idx is not None and 0 <= lane_idx < 4:
            btn = self.lane_buttons[lane_idx]
            self._led_flash_color[btn] = (255, 25, 25, 95)
            self._led_flash_until[btn] = now + 0.16

    def request_oled(self, line1: str, line2: str = "", line3: str = "") -> None:
        if self.backend != "serial":
            return
        self._pending_oled = (line1[:18], line2[:18], line3[:18])

    def set_oled_now(self, line1: str, line2: str = "", line3: str = "") -> None:
        if not self.connected or self.backend != "serial":
            return
        text = "|".join([line1[:18], line2[:18], line3[:18]])
        with self._io_lock:
            self._cmd_no_lock(f"OLED_TEXT {text}")
            self._last_oled_ts = time.perf_counter()

    def get_pressed_lanes(self) -> list[bool]:
        return list(self._pressed_lanes)

    # ── Интерактивная калибровка (Serial 13 кнопок или стоковый Gamepad) ────
    def wait_any_button(self, timeout_s: float = 12.0) -> Optional[int]:
        """Ждёт физического нажатия любой кнопки (или D-Pad оси на геймпаде)."""
        if not self.connected:
            return None
        was_running = self._running
        if was_running:
            self._stop_worker()

        found: Optional[int] = None
        try:
            if self.backend == "gamepad":
                if _IS_WIN and self._xinput_dll is not None and self._xinput_state_cls is not None:
                    st = self._xinput_state_cls()
                    res0 = self._xinput_dll.XInputGetState(self._xinput_slot, ctypes.byref(st))
                    prev_btns = _xinput_buttons_set(int(st.Gamepad.wButtons)) if res0 == 0 else set()
                    deadline = time.perf_counter() + timeout_s
                    while time.perf_counter() < deadline:
                        if self._xinput_dll.XInputGetState(self._xinput_slot, ctypes.byref(st)) != 0:
                            self.connected = False
                            break
                        cur_btns = _xinput_buttons_set(int(st.Gamepad.wButtons))
                        newly = cur_btns - prev_btns
                        if newly:
                            found = sorted(newly)[0]
                            break
                        prev_btns = cur_btns
                        time.sleep(0.004)
                    return found

                fd = self._js_fd
                if fd is None:
                    return None
                # Сбрасываем накопленные init/старые события
                while True:
                    try:
                        chunk = os.read(fd, _JS_EVENT_SIZE * 16)
                        if not chunk:
                            break
                    except BlockingIOError:
                        break
                ax_state: dict[int, int] = {}
                deadline = time.perf_counter() + timeout_s
                while time.perf_counter() < deadline:
                    rem = max(0.01, min(0.05, deadline - time.perf_counter()))
                    rdy, _, _ = select.select([fd], [], [], rem)
                    if not rdy:
                        continue
                    try:
                        data = os.read(fd, _JS_EVENT_SIZE * 16)
                    except BlockingIOError:
                        continue
                    except OSError:
                        self.connected = False
                        break
                    for off in range(0, len(data) - _JS_EVENT_SIZE + 1, _JS_EVENT_SIZE):
                        _ts, val, etype, num = struct.unpack_from(_JS_EVENT_FMT, data, off)
                        if etype & _JS_EVENT_INIT:
                            continue
                        if (etype & _JS_EVENT_BUTTON) and val == 1:
                            found = int(num)
                            break
                        if etype & _JS_EVENT_AXIS:
                            prev_sign = ax_state.get(num, 0)
                            cur_sign = 1 if val > 16000 else (-1 if val < -16000 else (0 if abs(val) < 12000 else prev_sign))
                            ax_state[num] = cur_sign
                            if cur_sign != 0 and cur_sign != prev_sign:
                                found = _axis_btn_code(num, cur_sign > 0)
                                break
                    if found is not None:
                        break
                return found

            with self._io_lock:
                prev = [False] * self.NUM_LEDS
                for i in range(self.NUM_LEDS):
                    prev[i] = "PRESSED" in self._cmd_no_lock(f"CHECK_BUTTON {i}")
                deadline = time.perf_counter() + timeout_s
                while time.perf_counter() < deadline:
                    for i in range(self.NUM_LEDS):
                        res = self._cmd_no_lock(f"CHECK_BUTTON {i}")
                        cur = "PRESSED" in res
                        if cur and not prev[i]:
                            found = i
                            self._cmd_no_lock(f"SET_LED_DIM {i} 0 255 100 80")
                            break
                        prev[i] = cur
                    if found is not None:
                        break
                    time.sleep(0.01)
                time.sleep(0.18)
                self._led_sent = [(-1, -1, -1, -1)] * self.NUM_LEDS
        finally:
            if was_running and self.connected:
                self._start_worker()
        return found

    # ── Фоновый поток ────────────────────────────────────────────────────────
    def _start_worker(self) -> None:
        if self._running:
            return
        self._running = True
        if self.backend == "gamepad":
            target = self._loop_xinput if (_IS_WIN and self._xinput_dll is not None) else self._loop_gamepad
        else:
            target = self._loop
        self._thread = threading.Thread(target=target, name="Haute42PollThread", daemon=True)
        self._thread.start()

    def _loop_xinput(self) -> None:
        """Опрос стокового Haute42 (GP2040-CE XInput) на Windows через xinput1_4.dll (~250 Гц)."""
        dll = self._xinput_dll
        slot = self._xinput_slot
        state_cls = self._xinput_state_cls
        if dll is None or state_cls is None or slot < 0:
            return
        st = state_cls()
        prev_btns: set[int] = set()
        while self._running and self.connected and self._xinput_dll is not None:
            try:
                rc = dll.XInputGetState(slot, ctypes.byref(st))
            except Exception:
                self.connected = False
                break
            if rc != 0:
                self.connected = False
                break
            now = time.perf_counter()
            cur_btns = _xinput_buttons_set(int(st.Gamepad.wButtons))
            if self._mode == "game" and cur_btns != prev_btns:
                for lane_idx, btn_code in enumerate(self.lane_buttons):
                    is_down = btn_code in cur_btns
                    was_down = self._pressed_lanes[lane_idx]
                    if is_down and not was_down:
                        if (now - self._last_press_ts[lane_idx]) >= 0.020:
                            self._last_press_ts[lane_idx] = now
                            self.events.put((lane_idx, now, True))
                    elif not is_down and was_down:
                        self.events.put((lane_idx, now, False))
                    self._pressed_lanes[lane_idx] = is_down
                if self.overdrive_button not in self.lane_buttons:
                    od_down = self.overdrive_button in cur_btns
                    if od_down and not self._od_pressed:
                        self.overdrive_events.put(now)
                    self._od_pressed = od_down
            prev_btns = cur_btns
            time.sleep(0.004)

    def _loop_gamepad(self) -> None:
        """Событийный опрос стокового Haute42 (GP2040-CE) / USB-геймпада через /dev/input/js*."""
        fd = self._js_fd
        if fd is None:
            return
        ax_state: dict[int, int] = {}

        def _handle_code(code: int, is_down: bool, now: float) -> None:
            if self._mode != "game":
                return
            for lane_idx, btn_code in enumerate(self.lane_buttons):
                if code != btn_code:
                    continue
                was_down = self._pressed_lanes[lane_idx]
                if is_down and not was_down:
                    if (now - self._last_press_ts[lane_idx]) >= 0.020:
                        self._last_press_ts[lane_idx] = now
                        self.events.put((lane_idx, now, True))
                elif not is_down and was_down:
                    self.events.put((lane_idx, now, False))
                self._pressed_lanes[lane_idx] = is_down
            if code == self.overdrive_button and code not in self.lane_buttons:
                if is_down and not self._od_pressed:
                    self.overdrive_events.put(now)
                self._od_pressed = is_down

        while self._running and self.connected and self._js_fd is not None:
            try:
                rdy, _, _ = select.select([fd], [], [], 0.03)
            except Exception:
                self.connected = False
                break
            if not rdy:
                continue
            try:
                data = os.read(fd, _JS_EVENT_SIZE * 32)
            except BlockingIOError:
                continue
            except OSError:
                self.connected = False
                break
            if not data:
                self.connected = False
                break
            now = time.perf_counter()
            for off in range(0, len(data) - _JS_EVENT_SIZE + 1, _JS_EVENT_SIZE):
                _ts, val, etype, num = struct.unpack_from(_JS_EVENT_FMT, data, off)
                if etype & _JS_EVENT_INIT:
                    continue
                if etype & _JS_EVENT_BUTTON:
                    _handle_code(int(num), val != 0, now)
                elif etype & _JS_EVENT_AXIS:
                    prev_sign = ax_state.get(num, 0)
                    cur_sign = 1 if val > 16000 else (-1 if val < -16000 else (0 if abs(val) < 12000 else prev_sign))
                    if cur_sign == prev_sign:
                        continue
                    ax_state[num] = cur_sign
                    if prev_sign != 0:
                        _handle_code(_axis_btn_code(num, prev_sign > 0), False, now)
                    if cur_sign != 0:
                        _handle_code(_axis_btn_code(num, cur_sign > 0), True, now)

    def _stop_worker(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None

    def _loop(self) -> None:
        festive_palette = [
            (255, 30, 50),   # Красный
            (20, 230, 90),   # Ёлочный зелёный
            (255, 195, 25),  # Золотой
            (40, 210, 255),  # Ледяной голубой
        ]

        while self._running and self.connected:
            now = time.perf_counter()
            if self._mode == "game":
                # 1. Быстрый опрос 4 игровых кнопок + 5-й кнопки Овердрайва (~2.5 мс)
                with self._io_lock:
                    for lane_idx, btn_idx in enumerate(self.lane_buttons):
                        res = self._cmd_no_lock(f"CHECK_BUTTON {btn_idx}")
                        if not self.connected:
                            break
                        is_down = "PRESSED" in res
                        was_down = self._pressed_lanes[lane_idx]
                        if is_down and not was_down:
                            if (now - self._last_press_ts[lane_idx]) >= 0.028:
                                self._last_press_ts[lane_idx] = now
                                self.events.put((lane_idx, now, True))
                        elif not is_down and was_down:
                            self.events.put((lane_idx, now, False))
                        self._pressed_lanes[lane_idx] = is_down

                    if self.connected and self.overdrive_button not in self.lane_buttons:
                        od_res = self._cmd_no_lock(f"CHECK_BUTTON {self.overdrive_button}")
                        od_down = "PRESSED" in od_res
                        if od_down and not self._od_pressed:
                            self.overdrive_events.put(now)
                        self._od_pressed = od_down

                    # 2. Обновление LED с лимитом max 2 команды за тик (убирает лаг-спайк при flash_miss!)
                    if self.connected:
                        self._flush_leds_locked(now, max_cmds=2)

                    # 3. Обновление OLED только в редкие безопасные паузы (OLED_TEXT занимает ~16.6 мс по I2C!)
                    if (
                        self.connected
                        and self._pending_oled is not None
                        and (now - self._last_oled_ts) >= 1.8
                        and (self._oled_guard_fn is None or self._oled_guard_fn())
                    ):
                        l1, l2, l3 = self._pending_oled
                        self._pending_oled = None
                        self._cmd_no_lock(f"OLED_TEXT {l1}|{l2}|{l3}")
                        self._last_oled_ts = now

                time.sleep(0.002)
            else:
                # В меню ожидания подсвечиваем ТОЛЬКО 4 рабочие кнопки (+ тусклая кнопка Overdrive)
                if (now - self._last_idle_ts) >= 0.22:
                    self._last_idle_ts = now
                    self._idle_step = (self._idle_step + 1) % 64
                    targets = [(0, 0, 0, 0)] * self.NUM_LEDS
                    breathe = 16 if (self._idle_step % 2 == 0) else 34
                    for lane_idx, btn_idx in enumerate(self.lane_buttons):
                        r, g, b = LANE_COLORS_RGB[lane_idx]
                        targets[btn_idx] = (r, g, b, breathe)
                    if self.overdrive_button not in self.lane_buttons:
                        targets[self.overdrive_button] = (255, 200, 30, 12)
                    self._led_targets = targets

                    with self._io_lock:
                        if self.connected:
                            self._flush_leds_locked(now)
                            if self._pending_oled is not None and (now - self._last_oled_ts) >= 0.3:
                                l1, l2, l3 = self._pending_oled
                                self._pending_oled = None
                                self._cmd_no_lock(f"OLED_TEXT {l1}|{l2}|{l3}")
                                self._last_oled_ts = now
                time.sleep(0.03)

    def _flush_leds_locked(self, now: float, max_cmds: int = 13) -> None:
        global_active = now < self._global_flash_until
        sent = 0
        for i in range(self.NUM_LEDS):
            if sent >= max_cmds:
                break
            if now < self._led_flash_until[i]:
                desired = self._led_flash_color[i]
            elif global_active and i not in self.lane_buttons:
                desired = self._global_flash_color
            else:
                desired = self._led_targets[i]

            if desired != self._led_sent[i]:
                r, g, b, pct = desired
                scaled_pct = (pct * self.global_brightness) // 100
                self._cmd_no_lock(f"SET_LED_DIM {i} {r} {g} {b} {scaled_pct}")
                if not self.connected:
                    return
                self._led_sent[i] = desired
                sent += 1
