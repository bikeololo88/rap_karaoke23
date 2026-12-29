#!/usr/bin/env python3
"""
record_dj_capture.py — «Моушн-капчур» диджея на Haute42 T13.

Проигрывает выбранный трек из очереди и записывает каждое нажатие и отпускание
4 верхних кнопок [4, 5, 6, 7] с миллисекундной привязкой к аудио-таймлайну трека.
Остановка досрочно и сохранение: кнопка #12 (Overdrive) или Ctrl+C.

Пример:
  /home/sasha/rap_karaoke23/.venv/bin/python /home/sasha/rap_karaoke23/record_dj_capture.py --track rocket
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from haute42_driver import Haute42Controller

CACHE_DIR = Path.home() / ".cache" / "rap_karaoke"
CAPTURES_DIR = ROOT / "captures"


def _find_track(query: str) -> dict:
    qf = CACHE_DIR / "queue.json"
    if not qf.exists():
        raise SystemExit(f"Не найден {qf}")
    q = json.loads(qf.read_text(encoding="utf-8"))
    items = q.get("items", [])
    ql = query.lower().strip()
    for it in items:
        hay = f"{it.get('artist', '')} {it.get('title', '')} {it.get('path', '')} {it.get('hash', '')}".lower()
        if ql in hay:
            return it
    avail = "\n".join(f"  - {it.get('artist', '')} — {it.get('title', '')}" for it in items)
    raise SystemExit(f"Трек по запросу '{query}' не найден. В очереди:\n{avail}")


def _best_stems(h: str) -> tuple[Path, Path]:
    for pref in (f"{h}_fast_", f"{h}_"):
        v = CACHE_DIR / f"{pref}vocals.wav"
        i = CACHE_DIR / f"{pref}instrumental.wav"
        if v.exists() and i.exists():
            return v, i
    raise SystemExit(f"Не найдены разделённые WAV-стемы для хэша {h}")


def _load_mix(voc_p: Path, inst_p: Path, voc_gain: float) -> tuple[np.ndarray, int]:
    inst, sr = sf.read(str(inst_p), dtype="float32")
    if inst.ndim == 1:
        inst = np.stack([inst, inst], axis=1)
    else:
        inst = inst[:, :2]
    if voc_gain > 0.001 and voc_p.exists():
        voc, _ = sf.read(str(voc_p), dtype="float32")
        if voc.ndim == 1:
            voc = np.stack([voc, voc], axis=1)
        else:
            voc = voc[:, :2]
        n = min(len(inst), len(voc))
        mix = inst[:n] * np.float32(0.88) + voc[:n] * np.float32(voc_gain)
    else:
        mix = inst * np.float32(0.92)
    np.clip(mix, -1.0, 1.0, out=mix)
    return mix.astype(np.float32), int(sr)


def _pair_notes(events: list[dict], lane_buttons: list[int], end_t: float) -> tuple[list[dict], list[dict]]:
    open_press: dict[int, float] = {}
    notes: list[dict] = []
    for ev in events:
        ln = int(ev["lane"])
        t = float(ev["t"])
        if ev["is_down"]:
            if ln not in open_press:
                open_press[ln] = t
        else:
            t0 = open_press.pop(ln, None)
            if t0 is not None:
                dur = max(0.0, t - t0)
                notes.append({
                    "start_s": round(t0, 4),
                    "end_s": round(t, 4),
                    "dur_s": round(dur, 4),
                    "lane": ln,
                    "btn": int(lane_buttons[ln]),
                    "is_hold": dur >= 0.25,
                })
    for ln, t0 in sorted(open_press.items()):
        dur = max(0.0, end_t - t0)
        notes.append({
            "start_s": round(t0, 4),
            "end_s": round(end_t, 4),
            "dur_s": round(dur, 4),
            "lane": ln,
            "btn": int(lane_buttons[ln]),
            "is_hold": dur >= 0.25,
        })
    notes.sort(key=lambda n: (n["start_s"], n["lane"]))

    # Группируем одновременные нажатия (±55 мс) в аккорды
    chords: list[dict] = []
    cur: list[dict] = []
    for n in notes:
        if not cur or (n["start_s"] - cur[0]["start_s"]) <= 0.055:
            cur.append(n)
        else:
            if len(cur) >= 2:
                chords.append({
                    "time_s": round(float(np.mean([x["start_s"] for x in cur])), 4),
                    "lanes": sorted({x["lane"] for x in cur}),
                    "btns": sorted({x["btn"] for x in cur}),
                    "max_dur_s": round(max(x["dur_s"] for x in cur), 4),
                })
            cur = [n]
    if len(cur) >= 2:
        chords.append({
            "time_s": round(float(np.mean([x["start_s"] for x in cur])), 4),
            "lanes": sorted({x["lane"] for x in cur}),
            "btns": sorted({x["btn"] for x in cur}),
            "max_dur_s": round(max(x["dur_s"] for x in cur), 4),
        })
    return notes, chords


def main() -> None:
    ap = argparse.ArgumentParser(description="Запись DJ-нажатий с Haute42 T13 под реальный трек")
    ap.add_argument("--track", default="rocket", help="Подстрока названия трека из очереди (по умолчанию rocket)")
    ap.add_argument("--start", type=float, default=0.0, help="Начать с секунды трека")
    ap.add_argument("--duration", type=float, default=0.0, help="Ограничить запись N секундами (0 = до конца или #12)")
    ap.add_argument("--voc", type=float, default=0.45, help="Громкость вокала (0.0 = только минус, 0.45 = хорошо слышно и бит, и рэп)")
    ap.add_argument("--dry-run", action="store_true", help="Проверить загрузку трека и контроллера без записи")
    args = ap.parse_args()

    item = _find_track(args.track)
    h = item["hash"]
    title = f"{item.get('artist', '').strip()} — {item.get('title', '').strip()}".strip(" —")
    voc_p, inst_p = _best_stems(h)
    mix, sr = _load_mix(voc_p, inst_p, args.voc)
    total_dur = len(mix) / float(sr)

    ctrl = Haute42Controller(global_brightness=70)
    hw_ok = ctrl.connect()
    if args.dry_run:
        print(f"DRY_RUN OK | track='{title}' ({h}) | dur={total_dur:.2f}s sr={sr} | Haute42={hw_ok} lanes={ctrl.lane_buttons} od=#{ctrl.overdrive_button}")
        if hw_ok:
            ctrl.disconnect()
        return

    if not hw_ok:
        raise SystemExit("Haute42 T13 не найден на /dev/ttyACM*. Подключи контроллер и попробуй снова.")

    ctrl.set_mode("game")
    ctrl.set_lane_approach([0.0, 0.0, 0.0, 0.0], od_ready=False)

    start_pos = max(0, min(len(mix) - sr, int(args.start * sr)))
    end_pos = len(mix) if args.duration <= 0.0 else min(len(mix), start_pos + int(args.duration * sr))

    lock = threading.Lock()
    state = {
        "pos": start_pos,
        "cb_pos": start_pos,
        "last_cb": 0.0,
        "dac_delay": 0.04,
        "done": False,
    }

    def _cb(outdata, frames, time_info, _status):
        with lock:
            outdata.fill(0)
            now_p = time.perf_counter()
            rem = end_pos - state["pos"]
            if rem <= 0:
                state["done"] = True
                return
            try:
                if time_info and time_info.outputBufferDacTime > 0 and time_info.currentTime > 0:
                    d = float(time_info.outputBufferDacTime - time_info.currentTime)
                    if 0.005 <= d <= 0.25:
                        state["dac_delay"] = 0.7 * state["dac_delay"] + 0.3 * d
            except Exception:
                pass
            state["cb_pos"] = state["pos"]
            state["last_cb"] = now_p
            n = min(frames, rem)
            outdata[:n] = mix[state["pos"] : state["pos"] + n]
            state["pos"] += n

    def _song_t(now_perf: float) -> float:
        with lock:
            base = state["cb_pos"] / float(sr)
            dt = max(0.0, min(0.075, now_perf - state["last_cb"])) if state["last_cb"] > 0.0 else 0.0
            return max(0.0, base + dt - state["dac_delay"])

    print(f"\n🎛  DJ МОУШН-КАПЧУР: {title}  ({args.start:.0f}с → {end_pos/sr:.0f}с)")
    print(f"    Haute42: {ctrl.port_name} | 4 кнопки: {ctrl.lane_buttons} | СТОП и СОХРАНИТЬ: #{ctrl.overdrive_button} или Ctrl+C")
    print("    Жми тапы, холды и аккорды так, как сам слышишь трек!\n")

    for k in (3, 2, 1):
        ctrl.request_oled("DJ CAPTURE", f"START IN {k}...", title[:14])
        print(f"  Старт через {k}…", flush=True)
        time.sleep(0.65)

    # Чистим буфер событий перед стартом музыки
    while not ctrl.events.empty():
        try:
            ctrl.events.get_nowait()
        except Exception:
            break
    while not ctrl.overdrive_events.empty():
        try:
            ctrl.overdrive_events.get_nowait()
        except Exception:
            break

    raw_events: list[dict] = []
    open_down: dict[int, float] = {}
    hold_cnt = 0
    tap_cnt = 0
    last_desc = "—"
    last_print = 0.0
    stream = sd.OutputStream(samplerate=sr, channels=2, callback=_cb, dtype="float32", blocksize=1024, latency=0.04)

    try:
        stream.start()
        while True:
            now_p = time.perf_counter()
            if state["done"]:
                break
            if not ctrl.overdrive_events.empty():
                try:
                    ctrl.overdrive_events.get_nowait()
                except Exception:
                    pass
                print("\n⏹  Остановлено кнопкой #12.")
                break

            while not ctrl.events.empty():
                try:
                    ln, ts, is_down = ctrl.events.get_nowait()
                except Exception:
                    break
                st = _song_t(ts)
                btn = int(ctrl.lane_buttons[ln])
                raw_events.append({"t": round(st, 4), "lane": int(ln), "btn": btn, "is_down": bool(is_down)})
                if is_down:
                    tap_cnt += 1
                    open_down[ln] = st
                    last_desc = f"▼ #{btn} @ {st:5.2f}s"
                    ctrl.flash_hit(ln, True)
                else:
                    t0 = open_down.pop(ln, None)
                    if t0 is not None:
                        dur = st - t0
                        if dur >= 0.25:
                            hold_cnt += 1
                            last_desc = f"━ #{btn} HOLD {dur:.2f}s"
                        else:
                            last_desc = f"▲ #{btn} tap {dur*1000:.0f}ms"

            ctrl.set_hold_lanes([i in open_down for i in range(4)])
            cur_t = _song_t(now_p)
            if now_p - last_print >= 0.12:
                last_print = now_p
                mm, ss = divmod(int(cur_t), 60)
                dm, ds = divmod(int(end_pos / sr), 60)
                print(f"\r  [{mm:02d}:{ss:02d} / {dm:02d}:{ds:02d}]  taps={tap_cnt:3d}  holds={hold_cnt:2d}  | {last_desc:<26s}", end="", flush=True)
                ctrl.request_oled(f"REC {mm:02d}:{ss:02d}", f"T:{tap_cnt} H:{hold_cnt}", f"#{ctrl.overdrive_button}=STOP")
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("\n⏹  Остановлено (Ctrl+C).")
    finally:
        rec_end = _song_t(time.perf_counter())
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        ctrl.set_hold_lanes([False, False, False, False])
        ctrl.set_mode("idle")
        ctrl.disconnect()

    print()
    notes, chords = _pair_notes(raw_events, ctrl.lane_buttons, rec_end)
    holds = [n for n in notes if n["is_hold"]]
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    out_p = CAPTURES_DIR / f"{h[:8]}_{ts_tag}.json"
    summary = {
        "total_notes": len(notes),
        "total_holds": len(holds),
        "hold_ratio_pct": round(100.0 * len(holds) / max(1, len(notes)), 1),
        "avg_hold_s": round(float(np.mean([n["dur_s"] for n in holds])), 3) if holds else 0.0,
        "chord_sizes": dict(sorted(Counter(len(c["lanes"]) for c in chords).items())),
        "lanes": dict(sorted(Counter(n["lane"] for n in notes).items())),
    }
    payload = {
        "track": title,
        "hash": h,
        "start_s": round(args.start, 3),
        "end_s": round(rec_end, 3),
        "lane_buttons": ctrl.lane_buttons,
        "summary": summary,
        "notes": notes,
        "chords": chords,
        "events": raw_events,
    }
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Сохранено: {out_p}")
    print(f"   Нот: {summary['total_notes']} | Холдов: {summary['total_holds']} ({summary['hold_ratio_pct']}%, ср. {summary['avg_hold_s']:.2f}с) | Аккордов: {summary['chord_sizes']} | Кнопки: {summary['lanes']}")


if __name__ == "__main__":
    main()
