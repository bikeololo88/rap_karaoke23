#!/usr/bin/env python3
"""Интеграционные тесты новогоднего дуо-режима Rap Karaoke × GTA Lowrider × Haute42."""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

import beat_engine
import haute42_driver
import newyear_stage
import rap_karaoke as rk
import rap_karaoke_app as app_mod
import rza_sounds


def test_rza_sounds_and_mangle():
    bank = rza_sounds.RzaSoundBank(44100)
    assert bank.using_real_samples, "Expected real RZA samples loaded from rza_samples/"
    roles = bank.available_roles()
    for r in rza_sounds.RZA_ROLES:
        assert roles.get(r, 0) >= 1, f"Expected >=1 RZA sample for role {r}, got {roles}"

    cow_lbl = bank.trigger_cursed(gain=0.95, role="cowbell")
    assert any(tok in cow_lbl.lower() for tok in ("коубелл", "каубелл", "вудблок", "бонго", "bong", "ток", "клип", "блип")), cow_lbl
    kick_lbl = bank.trigger_cursed(gain=0.95, role="kick")
    assert any(tok in kick_lbl.lower() for tok in ("кик", "саб", "бочка", "пинок", "808")), kick_lbl

    # Проверяем, что отключение всех кроме одного сэмпла оставляет ТОЛЬКО выбранный звук
    import shutil
    with tempfile.TemporaryDirectory() as td_rza:
        td_p = Path(td_rza)
        cat = bank.load_catalog()
        one = dict(cat[0])
        shutil.copy2(Path(__file__).resolve().parent / "rza_samples" / one["file"], td_p / one["file"])
        two = dict(cat[1])
        shutil.copy2(Path(__file__).resolve().parent / "rza_samples" / two["file"], td_p / two["file"])
        one["enabled"] = True
        two["enabled"] = False
        custom_bank = rza_sounds.RzaSoundBank(44100, samples_dir=td_p)
        custom_bank.save_catalog([one, two])
        picked = {custom_bank.trigger_cursed(role=r) for r in rza_sounds.RZA_ROLES}
        assert picked == {one["label"]}, f"Expected only enabled sample {one['label']}, got {picked}"

    names = set()
    for _ in range(25):
        names.add(bank.trigger_cursed(gain=0.9, heavy=False))
    assert len(names) >= 5, f"Expected varied RZA sounds, got {names}"
    # Проверка монофонии (choke): 25 подряд промахов держат ровно 1 голос, искры комбо сохраняются
    non_sparkle = [v for v in bank._voices if v.buf is not bank._combo_sparkle]
    assert len(non_sparkle) == 1, f"Expected monophonic choke (1 cursed voice), got {len(non_sparkle)}"
    bank.trigger_sparkle(0.32)
    bank.trigger_cursed(gain=0.48, heavy=False)
    assert any(v.buf is bank._combo_sparkle for v in bank._voices), "Cursed choke must preserve combo sparkle"
    assert sum(1 for v in bank._voices if v.buf is not bank._combo_sparkle) == 1

    out = np.zeros((2048, 2), dtype=np.float32)
    bank.mix_into(out, 1.0)
    assert float(np.max(np.abs(out))) > 0.05

    clean = np.sin(2 * np.pi * 110.0 * np.arange(1536) / 44100.0).astype(np.float32)
    clean_st = np.stack([clean, clean], axis=1)
    mangled = rza_sounds.mangle_instrumental_chunk(clean_st, sabotage=0.55, phase_idx=0, sr=44100)
    assert mangled.shape == clean_st.shape
    diff = float(np.mean(np.abs(mangled - clean_st)))
    assert 0.05 < diff < 0.35, f"Expected gentle lo-fi sabotage diff (no 67Hz ring), got {diff}"
    print(f"[PASS] Real RZA SoundBank roles={roles}, mono_choke=OK, samples={len(names)} variants, mild sabotage diff={diff:.3f}")


def test_role_classification():
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    sr = 44100
    dur = 12.0
    sig = np.zeros(int(sr * dur), dtype=np.float32)
    rng = np.random.default_rng(7)

    # 120 BPM (0.5s шаг): kick -> snare -> cowbell -> hat, плюс сонатные синтовые аккорды на 10..11.5с
    t_s = 2.0
    expected: list[tuple[float, str]] = []
    step_idx = 0
    while t_s < 9.6:
        s0 = int(t_s * sr)
        kind = ("kick", "snare", "cowbell", "hat")[step_idx % 4]
        expected.append((t_s, kind))
        if kind == "kick":
            n = int(0.18 * sr)
            tt = np.arange(n, dtype=np.float32) / sr
            f_inst = 50.0 + 95.0 * np.exp(-tt * 28.0)
            sig[s0 : s0 + n] += (0.85 * np.sin(2 * np.pi * np.cumsum(f_inst) / sr) * np.exp(-tt * 14.0)).astype(np.float32)
        elif kind == "snare":
            n = int(0.14 * sr)
            tt = np.arange(n, dtype=np.float32) / sr
            nz = rng.standard_normal(n).astype(np.float32)
            sos = butter(3, [1900.0, 4800.0], btype="bandpass", fs=sr, output="sos")
            burst = sosfiltfilt(sos, nz).astype(np.float32)
            sig[s0 : s0 + n] += (burst / (np.max(np.abs(burst)) + 1e-6) * 0.65 * np.exp(-tt * 20.0)).astype(np.float32)
        elif kind == "cowbell":
            n = int(0.18 * sr)
            tt = np.arange(n, dtype=np.float32) / sr
            bell = 0.55 * np.sin(2 * np.pi * 800.0 * tt) + 0.45 * np.sin(2 * np.pi * 1210.0 * tt)
            sig[s0 : s0 + n] += (bell * 0.70 * np.exp(-tt * 16.0)).astype(np.float32)
        else:
            n = int(0.09 * sr)
            tt = np.arange(n, dtype=np.float32) / sr
            nz = rng.standard_normal(n).astype(np.float32)
            sos = butter(3, [5500.0, 10500.0], btype="bandpass", fs=sr, output="sos")
            burst = sosfiltfilt(sos, nz).astype(np.float32)
            sig[s0 : s0 + n] += (burst / (np.max(np.abs(burst)) + 1e-6) * 0.55 * np.exp(-tt * 32.0)).astype(np.float32)
        t_s += 0.5
        step_idx += 1

    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "synth_roles.wav"
        sf.write(str(wav), np.stack([sig, sig], axis=1), sr)
        chart = beat_engine.build_beat_chart(wav, "role_test", "normal", cache_dir=Path(td), density=1.0)
        hits = {kind: 0 for kind in ("kick", "snare", "cowbell", "hat")}
        totals = {kind: 0 for kind in ("kick", "snare", "cowbell", "hat")}
        for ts, kind in expected:
            totals[kind] += 1
            if chart.role_at(ts) == kind:
                hits[kind] += 1
        acc = {k: f"{hits[k]}/{totals[k]}" for k in hits}
        for k in ("kick", "snare", "cowbell", "hat"):
            assert hits[k] >= totals[k] - 1, f"Low role accuracy for {k}: {acc}"
        # Также проверяем ноты реального кэш-трека
        inst = rk.CACHE_DIR / "56db7922ee0460088e67225198c3c262_instrumental.wav"
        real_chart = beat_engine.build_beat_chart(inst, "56db7922ee0460088e67225198c3c262", "normal", cache_dir=rk.CACHE_DIR, density=1.0)
        role_counts = {}
        for n in real_chart.notes:
            role_counts[n.role] = role_counts.get(n.role, 0) + 1
        assert len(role_counts) >= 3, f"Expected multiple detected roles in real song, got {role_counts}"
        print(f"[PASS] Role accuracy on synthetic track {acc}; real track role distribution={role_counts}")


def test_beat_chart_and_difficulties():
    inst = rk.CACHE_DIR / "56db7922ee0460088e67225198c3c262_instrumental.wav"
    assert inst.exists(), f"Missing cached instrumental: {inst}"
    counts = {}
    for diff in ("chill", "easy", "normal", "hard", "chaos"):
        chart = beat_engine.build_beat_chart(inst, "56db7922ee0460088e67225198c3c262", diff, cache_dir=rk.CACHE_DIR, density=1.0, use_osu=False)
        assert 60.0 <= chart.bpm <= 165.0, f"Unexpected BPM {chart.bpm}"
        assert len(chart.notes) > 20, f"Too few notes for {diff}: {len(chart.notes)}"
        for n in chart.notes:
            assert 0 <= n.lane < 4
            assert n.duration >= 0.0
        counts[diff] = len(chart.notes)

    # Проверяем, что повторный вызов бьёт в кэш _v21.json за <25 мс и НЕ читает WAV заново
    orig_extract = beat_engine._extract_band_features
    beat_engine._extract_band_features = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Cache hit must not read WAV!"))
    try:
        t0 = time.perf_counter()
        cached_c = beat_engine.build_beat_chart(inst, "56db7922ee0460088e67225198c3c262", "normal", cache_dir=rk.CACHE_DIR, density=1.0, use_osu=False)
        hit_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        beat_engine._extract_band_features = orig_extract
    assert hit_ms < 25.0, f"Expected cache hit <25ms, got {hit_ms:.1f}ms"
    assert len(cached_c.bass_env) > 100, "Expected cached bass_env loaded from JSON"
    trip_beats = np.array([0.0, 0.6, 1.2, 1.8], dtype=np.float32)
    q_end = beat_engine._snap_hold_end(0.0, 0.84, trip_beats, 0.6, max_shift_s=0.085)
    assert abs(q_end - 0.90) < 0.002, f"Expected hold end snap to half-beat 0.90s, got {q_end}"
    for zs, ze in cached_c.roll_zones:
        assert ze > zs >= 0.0

    # Проверяем детерминированный MD5-сид (одинаковый чарт между двумя свежими сборками)
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        da = beat_engine.build_beat_chart(inst, "det_test", "normal", cache_dir=Path(td1), density=1.0, use_osu=False)
        db = beat_engine.build_beat_chart(inst, "det_test", "normal", cache_dir=Path(td2), density=1.0, use_osu=False)
        assert [(n.time, n.lane, n.duration) for n in da.notes] == [(n.time, n.lane, n.duration) for n in db.notes]

    chart_half = beat_engine.build_beat_chart(inst, "56db7922ee0460088e67225198c3c262", "normal", cache_dir=rk.CACHE_DIR, density=0.5, use_osu=False)
    assert counts["chill"] < counts["normal"] <= counts["chaos"]
    assert len(chart_half.notes) < counts["normal"]
    holds_n = sum(1 for n in cached_c.notes if n.duration >= 0.30)
    print(f"[PASS] Beat charts {beat_engine.CHART_CACHE_VER} BPM={cached_c.bpm:.1f}, counts={counts}, djip_holds={holds_n}, end_snap=OK, cache_hit={hit_ms:.1f}ms, deterministic=OK")


def test_fast_dsp_stems_and_tiering():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        old_cache = rk.CACHE_DIR
        rk.CACHE_DIR = td_p
        try:
            mp3 = Path("/home/sasha/Karaoke/Downloads/NA - молодой калуга - Джип.mp3")
            assert mp3.exists()
            h = "test_fast_hash"
            t0 = time.perf_counter()
            vf, inf = rk.separate_stems_fast(mp3, h)
            dt = time.perf_counter() - t0
            assert vf.exists() and inf.exists()
            tier = rk.best_cached_stems(h)
            assert tier is not None and tier[2] == "fast"

            vr, ir = rk.separate_stems_passthru(mp3, h)
            assert vr.exists() and ir.exists()
            # 'fast' has priority over 'raw'
            assert rk.best_cached_stems(h)[2] == "fast"
            print(f"[PASS] Fast DSP stem separation on full Джип MP3: {dt:.2f}s (tier={tier[2]})")
        finally:
            rk.CACHE_DIR = old_cache


def test_haute42_hardware():
    # Проверяем API лимитера LED (max_cmds=2) и 5-ю кнопку Овердрайва без обязательного USB
    mock_ctrl = haute42_driver.Haute42Controller()
    assert mock_ctrl.overdrive_button not in mock_ctrl.lane_buttons
    sent_cmds = []
    mock_ctrl._cmd_no_lock = lambda cmd: sent_cmds.append(cmd) or "OK"
    mock_ctrl.connected = True
    mock_ctrl.set_hold_lanes([True, False, False, False])
    mock_ctrl.set_lane_approach([True, True, True, True], od_ready=True)
    mock_ctrl.flash_miss(1)
    mock_ctrl._flush_leds_locked(time.monotonic(), max_cmds=2)
    assert len(sent_cmds) <= 2, f"Expected <=2 LED cmds per poll tick, got {len(sent_cmds)}"
    mock_ctrl.set_overdrive_active(True)
    mock_ctrl.connected = False

    # Проверяем stock GP2040-CE / USB Gamepad парсер (/dev/input/js* через pipe) и раздельное сохранение маппингов
    import os as _os
    import struct as _struct
    with tempfile.TemporaryDirectory() as td_gp:
        orig_gmf = haute42_driver.GAME_MAPPING_FILE
        haute42_driver.GAME_MAPPING_FILE = Path(td_gp) / "map.json"
        r_fd, w_fd = _os.pipe()
        _os.set_blocking(r_fd, False)
        gp_c = haute42_driver.Haute42Controller()
        try:
            haute42_driver.save_game_mapping([4, 5, 6, 7], 12, backend="serial")
            haute42_driver.save_game_mapping([2, 3, 5, 4], 0, backend="gamepad")
            assert haute42_driver.load_game_mapping() == [4, 5, 6, 7]
            assert haute42_driver.load_gamepad_mapping() == [2, 3, 5, 4]
            gp_c._js_fd = r_fd
            gp_c.backend = "gamepad"
            gp_c.lane_buttons = [2, 3, 5, 4]
            gp_c.overdrive_button = 0
            gp_c.connected = True
            gp_c.set_mode("game")
            gp_c._start_worker()
            _os.write(w_fd, _struct.pack(haute42_driver._JS_EVENT_FMT, 1, 1, haute42_driver._JS_EVENT_BUTTON | haute42_driver._JS_EVENT_INIT, 2))
            _os.write(w_fd, _struct.pack(haute42_driver._JS_EVENT_FMT, 2, 1, haute42_driver._JS_EVENT_BUTTON, 2))
            _os.write(w_fd, _struct.pack(haute42_driver._JS_EVENT_FMT, 3, 0, haute42_driver._JS_EVENT_BUTTON, 2))
            _os.write(w_fd, _struct.pack(haute42_driver._JS_EVENT_FMT, 4, 1, haute42_driver._JS_EVENT_BUTTON, 5))
            _os.write(w_fd, _struct.pack(haute42_driver._JS_EVENT_FMT, 5, 1, haute42_driver._JS_EVENT_BUTTON, 0))
            time.sleep(0.08)
            got = []
            while not gp_c.events.empty():
                ln, _t, dn = gp_c.events.get_nowait()
                got.append((ln, dn))
            assert got == [(0, True), (0, False), (2, True)], got
            assert not gp_c.overdrive_events.empty()
        finally:
            gp_c.disconnect()
            _os.close(w_fd)
            haute42_driver.GAME_MAPPING_FILE = orig_gmf

    ctrl = haute42_driver.Haute42Controller()
    ok = ctrl.connect()
    if not ok:
        print("[SKIP] Haute42 T13 not connected on USB (/dev/ttyACM* absent); mock limiter/OD OK")
        return False
    if ctrl.backend == "gamepad":
        assert ctrl.lane_buttons == [2, 3, 5, 4], f"Expected GP2040 top-row mapping [2,3,5,4], got {ctrl.lane_buttons}"
        assert ctrl.overdrive_button not in ctrl.lane_buttons
        ctrl.set_mode("game")
        ctrl.set_hold_lanes([True, False, False, False])
        ctrl.set_lane_approach([True, False, False, False], od_ready=True)
        port = ctrl.port_name
        info = ctrl.device_info
        ctrl.disconnect()
        print(f"[PASS] Stock GP2040-CE / Gamepad verified on {port}: {info} (lanes={ctrl.lane_buttons}, OD={ctrl.format_button(ctrl.overdrive_button)})")
        return True
    assert ctrl.lane_buttons == [4, 5, 6, 7], f"Expected top-row hitbox mapping [4,5,6,7], got {ctrl.lane_buttons}"
    assert ctrl.overdrive_button not in ctrl.lane_buttons
    ctrl.set_mode("game")
    ctrl.set_hold_lanes([True, False, False, False])
    ctrl.set_lane_approach([True, False, False, False], od_ready=True)
    ctrl.flash_hit(0, True)
    ctrl.flash_miss(1)
    ctrl.request_oled("TEST P2 x5", "PTS 1200 (95%)", "V BIT!")
    port = ctrl.port_name
    info = ctrl.device_info
    time.sleep(0.25)
    ctrl.disconnect()
    print(f"[PASS] Haute42 T13 hardware verified on {port}: {info} (OD=#{ctrl.overdrive_button}, max_cmds=2 OK)")
    return True


def test_ui_stage_and_leaderboard():
    app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        app_mod.LEADERBOARD_FILE = td_p / "leaderboard.json"
        app_mod.SETTINGS_FILE = td_p / "settings.json"

        win = app_mod.MainWindow()
        # Проверяем, что Джип в очереди распознан с полным хэшем как кэшированный
        found_cached = [it for it in win.queue.items if win.queue.is_processed(it)]
        print(f"Queue items: {len(win.queue.items)}, cached: {len(found_cached)}")

        # Регресс-тест выбора трека в очереди: одиночный клик/выбор обновляет queue.current и _play_current() играет выбранный!
        if len(win.queue.items) >= 4:
            orig_cur = win.queue.current
            orig_qf = app_mod.QUEUE_FILE
            app_mod.QUEUE_FILE = td_p / "queue.json"
            try:
                win.queue.current = 3
                win.queue_panel.refresh()
                assert win.queue_panel.lst.currentRow() == 3
                win.queue_panel.lst.setCurrentRow(2)
                assert win.queue.current == 2, f"Expected queue.current=2 after selecting Rocket, got {win.queue.current}"
                assert win.queue_panel.lst.item(2).text().startswith("▶")
                assert win.queue_panel.lst.item(3).text().startswith(" ")
                picked = []
                orig_pi = win._play_idx
                win._play_idx = lambda i, force_fast=False: picked.append(i)
                try:
                    win._play_current()
                finally:
                    win._play_idx = orig_pi
                assert picked == [2], f"Expected _play_current() to launch idx=2, got {picked}"
            finally:
                app_mod.QUEUE_FILE = orig_qf
                win.queue.current = orig_cur
                win.queue.save()
                win.queue_panel.refresh()

        # Готовим данные для DuoStageWindow из кэшированного трека
        h = "56db7922ee0460088e67225198c3c262"
        words = json.loads((rk.CACHE_DIR / f"{h}_timings.json").read_text(encoding="utf-8"))
        data = {
            "vocals": str(rk.CACHE_DIR / f"{h}_vocals.wav"),
            "instrumental": str(rk.CACHE_DIR / f"{h}_instrumental.wav"),
            "words": words,
            "file_hash": h,
            "artist": "молодой калуга",
            "title": "Джип",
        }
        settings = {
            "player1_name": "Саня МС",
            "player2_name": "Коля Haute42",
            "beat_difficulty": "normal",
            "words_per_line": 6,
            "duo_mode": True,
        }

        stage = newyear_stage.DuoStageWindow(data, settings, haute42=win.haute42, duo_mode=True)
        stage.resize(1280, 760)
        assert stage._highway_mode == "gh4", f"Expected default gh4 mode, got {stage._highway_mode}"

        # Симулируем попадание в первую ноту
        first_note = stage.chart.notes[0]
        orig_dur = first_note.duration
        stage._handle_lane_press(
            first_note.lane,
            first_note.time,
            time.perf_counter(),
            stage.diff.perfect_ms / 1000.0,
            stage.diff.good_ms / 1000.0,
        )
        assert first_note.hit_state == "perfect"
        assert stage.p2_score == 150
        assert stage.combo == 1

        # Симулируем лестницу промахов RZA:
        # 1-й промах -> тихо (только soft duck, без RZA и без порчи бита)
        second_note = stage.chart.notes[1]
        wrong_lane = (second_note.lane + 1) % 4
        stage._handle_lane_press(
            wrong_lane,
            second_note.time,
            time.perf_counter(),
            stage.diff.perfect_ms / 1000.0,
            stage.diff.good_ms / 1000.0,
        )
        assert second_note.hit_state == "miss"
        assert stage.combo == 0
        assert stage.miss_streak == 1
        assert stage.rza_fails == 0, "1st miss must stay quiet (duck only)"
        assert stage.audio._duck_only >= 0.18
        assert stage.audio.sabotage_level == 0.0
        assert stage.last_rza_label == ""

        # 2-й промах подряд -> тихий RZA по роли БЕЗ саботажа
        stage._register_miss(wrong_lane, time.perf_counter(), "MISS", count_miss_note=False, role="kick")
        assert stage.miss_streak == 2
        assert stage.rza_fails == 1
        assert stage.audio.sabotage_level == 0.0, "2nd miss must not enable sabotage"
        assert stage.last_rza_label != ""

        # 3-й промах сразу (внутри кулдауна 3.5с) -> подавляется до duck, без наслоения RZA
        stage._register_miss(wrong_lane, time.perf_counter(), "MISS", count_miss_note=False, role="snare")
        assert stage.rza_fails == 1, "Cooldown 3.5s must prevent stacked RZA sound"
        assert stage.audio.sabotage_level == 0.0

        # Срыв большого комбо (>=10) после кулдауна -> полный мягкий RZA Moment (sabotage=0.55, hold=0.18)
        stage.audio._last_rza_sfx_ts = -10.0
        stage.audio._last_heavy_ts = -10.0
        stage.combo = 12
        stage.miss_streak = 0
        stage._register_miss(wrong_lane, time.perf_counter(), "MISS", count_miss_note=False, role="synth")
        assert stage.rza_fails == 2
        assert abs(stage.audio.sabotage_level - 0.55) < 0.01
        assert abs(stage.audio._sabotage_hold - 0.18) < 0.01

        # Проверка Hold/Sustain + Whammy перенесена на Garik (у него честные HPSS/basic-pitch холды!)
        # Здесь проверяем Overdrive и перезапуск на Djip.

        # Проверка калибратора задержки (8 кликов: нажатие на +45мс позже -> offset -45мс)
        calib = newyear_stage.AudioOffsetCalibDialog(haute42=None, parent=stage)
        calib._t0_perf = 100.0
        for ci in range(4):
            calib._record_tap(100.0 + 0.40 + ci * calib.PERIOD_S + 0.045)
        calib._finish()
        assert calib.result_offset_ms is not None and abs(calib.result_offset_ms - (-45)) <= 2, calib.result_offset_ms

        # Проверка Overdrive (2x множитель + Анти-RZA щит)
        stage.hype = 100.0
        stage._activate_overdrive(time.perf_counter())
        assert stage._is_overdrive(time.perf_counter()) and stage._od_shield == 2
        fails_before = stage.rza_fails
        stage._register_miss(0, time.perf_counter(), "✖ ТЕСТ ЩИТ", role="kick")
        assert stage.rza_fails == fails_before and stage._od_shield == 1, "Overdrive shield must block miss"
        stage._overdrive_until = 0.0
        stage._od_shield = 0

        # Проверка мгновенного restart_round()
        stage.restart_round()
        assert stage.p2_score == 0 and stage.combo == 0 and stage.rza_fails == 0 and stage.hype == 0.0
        assert all(n.hit_state == "pending" and n.hold_state == "none" for n in stage.chart.notes[:5])
        assert first_note.duration == orig_dur

        # Подготавливаем зрелищный кадр gh4 (с активным холдом, хайпом и видимой roll-зоной)
        preview_dir = Path("/home/sasha/.gemini/antigravity-cli/brain/26660bf1-01bf-4a27-89dc-db71545118d3/scratch")
        preview_dir.mkdir(parents=True, exist_ok=True)
        vis_hold = next((n for n in stage.chart.notes if n.duration >= 0.45 and n.time > 3.0), stage.chart.notes[0])
        stage.hype = 72.0
        stage.combo = 12
        stage.p2_score = 4250
        stage.audio._pos = int(max(0.0, vis_hold.time - 0.35) * stage.audio.sr)
        stage.audio._cb_pos_samples = stage.audio._pos
        stage._note_cursor = 0
        pm = stage.grab()
        assert pm.width() == 1280 and pm.height() == 760
        pm.save(str(preview_dir / "stage_preview.png"))

        # Проверка классического режима gta1 + глитч-саботаж (miss_streak=3)
        stage._toggle_highway_mode(False)
        stage.miss_streak = 3
        stage.grab().save(str(preview_dir / "stage_gta1_preview.png"))
        stage._toggle_highway_mode(True)
        stage.miss_streak = 0

        # Отдельное превью вертикального GH4 на ДЖОН ГАРИК — СИЯТЬ (проверяем переливающийся lead-холд!)
        h_g = "a2d45d2949defe2b33096a3f6cf5589d"
        if (rk.CACHE_DIR / f"{h_g}_instrumental.wav").exists() and (rk.CACHE_DIR / f"{h_g}_timings.json").exists():
            g_words = json.loads((rk.CACHE_DIR / f"{h_g}_timings.json").read_text(encoding="utf-8"))
            g_data = {
                "vocals": str(rk.CACHE_DIR / f"{h_g}_vocals.wav"),
                "instrumental": str(rk.CACHE_DIR / f"{h_g}_instrumental.wav"),
                "words": g_words,
                "file_hash": h_g,
                "artist": "ДЖОН ГАРИК",
                "title": "СИЯТЬ",
            }
            g_stage = newyear_stage.DuoStageWindow(g_data, settings, haute42=win.haute42, duo_mode=True)
            g_stage.resize(1280, 760)
            lead_n = next((n for n in g_stage.chart.notes if n.sustain_kind == "lead"), None)
            assert lead_n is not None, "Expected melodic 'lead' hold on Garik СИЯТЬ!"
            # Проверяем Hold/Sustain + Whammy + 1.06 boost на одиночном честном холде Garik!
            single_hold = next((n for n in g_stage.chart.notes if n.chord_id == -1 and n.duration >= 0.44), None)
            assert single_hold is not None, "Expected single hold note on Garik СИЯТЬ"
            g_stage._kb_pressed[single_hold.lane] = True
            g_stage._kb_events.append((single_hold.lane, time.perf_counter(), True))
            g_stage._process_rhythm_step(single_hold.time, time.perf_counter(), 0.016)
            assert single_hold.hold_state == "holding" and single_hold.lane in g_stage._active_holds
            assert abs(g_stage.audio.chord_boost - 1.06) < 0.01, f"Expected 1.06 boost on single hold, got {g_stage.audio.chord_boost}"
            hype_before = g_stage.hype
            g_stage._kb_events.append((3 - single_hold.lane, time.perf_counter(), True))
            g_stage._process_rhythm_step(single_hold.time + 0.12, time.perf_counter(), 0.12)
            assert g_stage.hype > hype_before, "Expected Whammy opposite-lane press to charge Hype"
            g_stage._kb_pressed[single_hold.lane] = False
            g_stage._kb_events.append((single_hold.lane, time.perf_counter(), False))
            g_stage._process_rhythm_step(single_hold.time + single_hold.duration - 0.05, time.perf_counter(), 0.05)
            assert single_hold.hold_state == "done" and g_stage._hold_pts_total > 0
            g_stage.restart_round()
            g_stage.hype = 65.0
            g_stage.combo = 8
            g_stage.p2_score = 3100
            g_stage.audio._pos = int(max(0.0, lead_n.time - 0.65) * g_stage.audio.sr)
            g_stage.audio._cb_pos_samples = g_stage.audio._pos
            g_stage.grab().save(str(preview_dir / "garik_vertical_preview.png"))
            g_stage._stop()

        # 4. Проверяем v9 basic-pitch (ONNX), 3–4-кнопочные супер-аккорды и Caramel превью
        h_c = "1861404e864101002564f99397269c36"
        c_inst = rk.CACHE_DIR / f"{h_c}_fast_instrumental.wav"
        if c_inst.exists() and (rk.CACHE_DIR / f"{h_c}_timings.json").exists():
            import midi_mapper
            assert midi_mapper.is_available(), "Expected basic-pitch ONNX model available"
            clusters = midi_mapper.transcribe_basic_pitch_clusters(c_inst, h_c, cache_dir=rk.CACHE_DIR)
            assert any(int(cl.get("distinct_pcs", 1)) >= 3 for cl in clusters), "Expected >=3-voice chord clusters on Caramel"

            c_words = json.loads((rk.CACHE_DIR / f"{h_c}_timings.json").read_text(encoding="utf-8"))
            c_data = {
                "vocals": str(rk.CACHE_DIR / f"{h_c}_fast_vocals.wav"),
                "instrumental": str(c_inst),
                "words": c_words,
                "file_hash": h_c,
                "artist": "PHARAOH",
                "title": "Caramel",
            }
            c_stage = newyear_stage.DuoStageWindow(c_data, settings, haute42=win.haute42, duo_mode=True)
            c_stage.resize(1280, 760)
            # Используем локальный движок (use_osu=False), чтобы тестировать 4-кнопочный супер-аккорд-холд независимо от .osu
            c_stage.chart = beat_engine.build_beat_chart(c_inst, h_c, "normal", cache_dir=rk.CACHE_DIR, use_osu=False)
            # Находим 4-кнопочный супер-аккорд-холд на Caramel
            by_cid: dict[int, list] = {}
            for cn in c_stage.chart.notes:
                if cn.chord_id != -1:
                    by_cid.setdefault(cn.chord_id, []).append(cn)
            super4 = next((v for v in by_cid.values() if len(v) == 4 and any(x.duration >= 0.38 for x in v)), None)
            assert super4 is not None, "Expected 4-button super-chord hold on Caramel normal v9"
            super4 = sorted(super4, key=lambda x: x.lane)

            # (a) _mark_chord_miss помечает ВСЕ 4 ноты и даёт 1 промах (тихий duck на 1-м промахе)
            idx0 = c_stage.chart.notes.index(super4[0])
            c_stage._mark_chord_miss(super4[0].chord_id, idx0, time.perf_counter(), "MISS", role=super4[0].role)
            assert all(x.hit_state == "miss" for x in super4), "Expected all 4 notes marked miss"
            assert c_stage.miss_cnt == 1 and c_stage.rza_fails == 0 and c_stage.audio._duck_only >= 0.18

            # (b) Ранний сброс 4-кнопочного холда -> мягкий soft_duck (1 раз в 0.18с), 0 вызовов trigger_miss!
            c_stage.restart_round()
            t_now = time.perf_counter()
            miss_calls = []
            duck_calls = []
            orig_tm = c_stage.audio.trigger_miss
            orig_sd = c_stage.audio.trigger_soft_duck
            c_stage.audio.trigger_miss = lambda *a, **kw: miss_calls.append((a, kw)) or "TEST"
            c_stage.audio.trigger_soft_duck = lambda amount=0.22: duck_calls.append(amount)
            try:
                for x in super4:
                    x.hit_state = "perfect"
                    x.hold_state = "holding"
                    c_stage._active_holds[x.lane] = x
                    c_stage._kb_pressed[x.lane] = True
                # Whammy НЕ должен перехватывать нажатие во время аккорд-холда
                c_stage._process_rhythm_step(super4[0].time + 0.05, t_now, 0.016)
                assert c_stage.audio.chord_boost > 1.05, "Expected +1dB chord_boost while holding 4-btn super-chord"
                hype_pre = c_stage.hype
                c_stage._kb_events.append((3, t_now + 0.01, True))
                c_stage._process_rhythm_step(super4[0].time + 0.10, t_now + 0.02, 0.02)
                assert c_stage.hype <= hype_pre + 0.01, "Whammy must stay disabled during chord hold"
                # Отпускаем все 4 кнопки сразу -> 0 вызовов RZA trigger_miss, ровно 1 мягкий duck!
                miss_calls.clear()
                duck_calls.clear()
                c_stage._last_hold_break_ts = 0.0
                for x in super4:
                    c_stage._break_hold(x, x.lane, t_now + 0.20)
                assert len(miss_calls) == 0, f"Expected 0 RZA misses on hold release, got {len(miss_calls)}"
                assert len(duck_calls) == 1, f"Expected 1 soft duck on 4-btn release, got {len(duck_calls)}"
            finally:
                c_stage.audio.trigger_miss = orig_tm
                c_stage.audio.trigger_soft_duck = orig_sd

            # (b2) +35мс прощение «позднего пальца» на 4-й кнопке супер-аккорда
            c_stage.restart_round()
            good_s = c_stage.diff.good_ms / 1000.0
            perf_s = c_stage.diff.perfect_ms / 1000.0
            super4[0].hit_state = "perfect"
            c_stage._handle_lane_press(super4[3].lane, super4[3].time + good_s + 0.022, time.perf_counter(), perf_s, good_s)
            assert super4[3].hit_state == "good", f"Expected +35ms late-finger chord forgiveness, got {super4[3].hit_state}"

            # (c) Скриншот супер-аккорд-холда на вертикальном GH4!
            c_stage.restart_round()
            c_stage.hype = 80.0
            c_stage.combo = 14
            c_stage.p2_score = 5400
            c_stage.audio._pos = int(max(0.0, super4[0].time - 0.52) * c_stage.audio.sr)
            c_stage.audio._cb_pos_samples = c_stage.audio._pos
            c_stage.grab().save(str(preview_dir / "caramel_chord_preview.png"))
            c_stage._stop()
            print(f"[PASS] v12 Caramel HPSS super-chord ({len(super4)} btns at t={super4[0].time:.2f}s, dur={super4[0].duration:.2f}s): miss/cooldown/boost(1.12)/late-finger(+35ms)/whammy-guard OK")

        win.resize(1120, 740)
        win.grab().save(str(preview_dir / "main_preview.png"))

        picker = app_mod.RzaSoundPickerDialog(win._rza_preview, win)
        picker.setStyleSheet(app_mod.DARK_STYLE)
        picker.resize(780, 560)
        p_pm = picker.grab()
        assert p_pm.width() > 0
        p_pm.save(str(preview_dir / "rza_picker_preview.png"))

        # Проверка сохранения дуэт-лидерборда и диалога итогов
        captured = []
        stage.session_finished.connect(captured.append)
        stage._stop()
        assert len(captured) == 1
        summary = captured[0]
        assert summary["p1_name"] == "Саня МС"
        assert summary["p2_name"] == "Коля Haute42"
        assert "hold_pts" in summary and "od_activations" in summary

        lb = app_mod.Leaderboard()
        lb.add_duo(summary)
        rows = lb.all_scores(duo_only=True)
        assert len(rows) == 1
        assert rows[0]["p1_name"] == "Саня МС"
        assert rows[0]["p2_name"] == "Коля Haute42"

        res_dlg = newyear_stage.DuoResultsDialog(summary)
        res_dlg.setStyleSheet(app_mod.DARK_STYLE)
        res_pm = res_dlg.grab()
        assert res_pm.width() > 0
        res_pm.save(str(preview_dir / "results_preview.png"))

        win.close()
        print("[PASS] MainWindow + DuoStageWindow (gh4/gta1/holds/whammy/OD/restart) + DuoResultsDialog + Leaderboard OK")


def test_vocal_scorer_and_lyrics_fixes():
    import vocal_scorer

    # 1. Регресс-тест краша str.maketrans в phonetic_slang
    sample_words = [
        {"word": "скрр", "start": 0.1, "end": 0.4},
        {"word": "йоу", "start": 0.5, "end": 0.8},
        {"word": "щёт", "start": 0.9, "end": 1.2},
    ]
    ph = rk.phonetic_slang(sample_words)
    assert len(ph) == 3

    # 2. Регресс-тест _parse_lrc (нет инвертированных слов end < start)
    lrc = "[00:16.40] Я тоже был на дне я тоже ощущал слом\n[00:18.90] Бро мне было плохо я молился перед сном\n"
    parsed = rk._parse_lrc(lrc)
    assert parsed and not rk.has_invalid_timings(parsed), parsed
    for i in range(len(parsed) - 1):
        assert parsed[i]["start"] < parsed[i]["end"] <= parsed[i + 1]["start"] + 0.02

    # 3. _align_canonical_lyrics сохраняет живое фристайл-интро и не портит несходный фристайл
    whisper_live = [
        {"word": "Джон", "start": 2.0, "end": 2.4},
        {"word": "Гарик", "start": 2.4, "end": 2.8},
        {"word": "лайв", "start": 2.9, "end": 3.3},
        {"word": "сиять", "start": 3.4, "end": 3.9},
        {"word": "Я", "start": 5.0, "end": 5.2},
        {"word": "тоже", "start": 5.2, "end": 5.5},
        {"word": "был", "start": 5.5, "end": 5.8},
        {"word": "на", "start": 5.8, "end": 6.0},
        {"word": "дне", "start": 6.0, "end": 6.3},
    ]
    aligned_live = rk._align_canonical_lyrics(whisper_live, "Я тоже был на дне")
    aligned_text = " ".join(w["word"] for w in aligned_live)
    assert "Гарик" in aligned_text and "дне" in aligned_text, aligned_text

    # Фонетическое DP-выравнивание сбитого сленга (как Rocket на tiny Whisper)
    whisper_garbled = [
        {"word": "Что", "start": 9.8, "end": 10.1},
        {"word": "буду", "start": 10.1, "end": 10.5},
        {"word": "фрестудек", "start": 10.5, "end": 11.2},
        {"word": "суприм", "start": 11.3, "end": 11.8},
        {"word": "блог", "start": 11.9, "end": 12.4},
    ]
    aligned_phonetic = rk._align_canonical_lyrics(whisper_garbled, "Ща будут фристули Supreme блок")
    assert [w["word"] for w in aligned_phonetic] == ["Ща", "будут", "фристули", "Supreme", "блок"], aligned_phonetic

    # 4. VocalScorer (Silero VAD + 50 Гц поток + живые очки Игрока 1)
    scorer = vocal_scorer.RapScorer(enable_asr=False)
    scorer.set_words([{"word": "сиять", "start": 1.0, "end": 2.0}, {"word": "фристайл", "start": 2.2, "end": 3.5}])
    sr = vocal_scorer.MicEngine.SR
    t = np.arange(int(sr * 2.4), dtype=np.float32) / sr
    # Речеподобный слоговой сигнал в голосовой полосе 300–1400 Гц
    syll = 0.5 + 0.5 * np.sin(2 * np.pi * 4.2 * t)
    voice_sig = (
        0.18 * syll * (np.sin(2 * np.pi * 420.0 * t) + 0.6 * np.sin(2 * np.pi * 890.0 * t) + 0.3 * np.sin(2 * np.pi * 1450.0 * t))
    ).astype(np.float32)
    scorer.vocal_env = np.clip(np.abs(np.sin(np.linspace(0, 8, 250))), 0.1, 1.0).astype(np.float32)
    scorer.vocal_onset = scorer.vocal_env.copy()

    fl1, cv1 = scorer.score_audio(voice_sig, 2.2, playback_rms=0.05)
    assert scorer.vad_active and fl1 > 30.0, f"Expected active vocal flow, got vad={scorer.vad_active} flow={fl1}"
    for tick_t in (2.6, 3.0, 3.5, 4.3):
        scorer.score_audio(voice_sig, tick_t, playback_rms=0.05)
    awards = scorer.consume_awards()
    assert scorer.live_points > 0 and scorer.total_p1_points > 0, f"Expected live P1 points, got {scorer.live_points}"
    assert awards, "Expected popup awards for P1 flow"

    # Проверка подавления тишины при громком фоне колонок
    quiet = np.random.default_rng(1).normal(0, 0.002, len(voice_sig)).astype(np.float32)
    scorer.score_audio(quiet, 5.0, playback_rms=0.35)
    assert not scorer.vad_active, "Bleed gate should ignore quiet noise when speakers are loud"

    # Проверка load_vocal_array + дискового кэша .npz
    with tempfile.TemporaryDirectory() as td_v:
        sc_a = vocal_scorer.RapScorer(enable_asr=False)
        sc_a.load_vocal_array(voice_sig, sr, track_hash="vtest", cache_dir=Path(td_v))
        assert (Path(td_v) / "vtest_vocal_env_50.npz").exists()
        sc_b = vocal_scorer.RapScorer(enable_asr=False)
        sc_b.load_vocal_array(np.zeros(100, dtype=np.float32), sr, track_hash="vtest", cache_dir=Path(td_v))
        assert sc_b.vocal_env is not None and np.allclose(sc_a.vocal_env, sc_b.vocal_env)

    # Проверка, что в get_timings больше нет захардкоженного "large-v3" и есть кэши моделей
    import inspect
    gt_src = inspect.getsource(rk.get_timings)
    assert 'load_model("large-v3"' not in gt_src, "Hardcoded large-v3 should be removed!"
    assert hasattr(rk, "_WHISPER_MODELS") and hasattr(rk, "_MDX_SESSIONS")
    # Регресс-тест очистки имён YouTube и запросов Genius (feat. / Премьера трека / год)
    ga, gt = rk.guess_meta("RUS TRACKS  - Платина feat. LIL VAN - Булки (Премьера трека, 2021).webm")
    assert gt == "Булки", f"Expected cleaned title 'Булки', got {(ga, gt)}"
    gqs = rk.genius_search_queries("Платина feat. LIL VAN", "Булки (Премьера трека, 2021)")
    assert gqs[0] == "Платина Булки", f"Expected 'Платина Булки' first, got {gqs}"
    print(f"[PASS] VocalScorer (Silero/Flow/Bleed gate/NPZ cache) live_pts={scorer.live_points} total={scorer.total_p1_points} + Whisper cache/LRC/slang fixes")


def test_intro_buzz_beat_alignment():
    h = "fbbeabc7732d158c1802be5841868469"
    inst = rk.CACHE_DIR / f"{h}_fast_instrumental.wav"
    if not inst.exists():
        print("[SKIP] Rocket cached WAV absent")
        return
    feats = np.load(rk.CACHE_DIR / f"{h}_features_{beat_engine.FEAT_CACHE_VER}.npz")
    bts = feats["beats"]
    ch = beat_engine.build_beat_chart(inst, h, "normal", cache_dir=rk.CACHE_DIR, use_osu=False)
    buzz_holds = [n for n in ch.notes if n.time < 16.5 and n.duration >= 0.70 and n.sustain_kind == "lead"]
    uniq_t = sorted(set(round(n.time, 3) for n in buzz_holds))
    assert len(uniq_t) >= 2, f"Expected >=2 beat-aligned intro buzz holds, got {uniq_t}"
    for t in uniq_t:
        db = float(np.min(np.abs(bts - t)))
        assert db <= 0.04, f"Intro buzz hold t={t} off beat grid by {db:.3f}s!"
    # Verify Rocket 43..55s ("Чекай, сучка, лук") has zero fake off-beat basic-pitch piano chords!
    fr = feats["full_rms"]
    nz = fr[fr > 0.02]
    qt = max(0.03, min(0.18, max(float(np.percentile(nz, 18)), float(np.percentile(nz, 75)) * 0.45)))
    fake_piano = []
    seen_ch = set()
    for n in ch.notes:
        if n.chord_id == -1 or n.chord_id in seen_ch or n.role != "synth":
            continue
        seen_ch.add(n.chord_id)
        grp = [x for x in ch.notes if x.chord_id == n.chord_id]
        if len(grp) != 2 or fr[min(len(fr) - 1, int(n.time * 200))] < qt:
            continue
        bi = int(np.argmin(np.abs(bts - n.time)))
        per = float(bts[min(len(bts) - 1, bi + 1)] - bts[bi])
        frac = abs(n.time - float(bts[bi])) / max(per, 0.2)
        if 0.16 < frac < 0.36 and n.duration < 0.45:
            fake_piano.append((round(n.time, 2), round(frac, 2)))
    assert not fake_piano, f"Found fake off-beat synth chords: {fake_piano}"
    drop_4btns = sorted(set(n.time for n in ch.notes if n.chord_id != -1 and sum(1 for x in ch.notes if x.chord_id == n.chord_id) == 4))
    assert len(drop_4btns) >= 2, f"Expected >=2 real Rocket drops, got {drop_4btns}"
    print(f"[PASS] Intro buzz holds ({len(uniq_t)} beat-aligned, {beat_engine.CHART_CACHE_VER}): {uniq_t}, drops={[round(x,2) for x in drop_4btns]}, fake_piano=0")


def test_osu_4k_parser_and_mapper_hook():
    import mapperatorinator_runner

    sample_osu = """osu file format v14
[General]
Mode: 3
[Difficulty]
CircleSize:4
[TimingPoints]
0,750,4,2,1,100,1,0
[HitObjects]
64,192,1000,128,0,1800:0:0:0:0:
448,192,1000,128,0,1800:0:0:0:0:
192,192,2000,1,0,0:0:0:0:
320,192,2000,1,0,0:0:0:0:
64,192,3000,128,0,4200:0:0:0:0:
192,192,3000,128,0,4200:0:0:0:0:
320,192,3000,128,0,4200:0:0:0:0:
448,192,5000,1,8,0:0:0:0:
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        osu_p = td_p / "test_hash_osu.osu"
        osu_p.write_text(sample_osu, encoding="utf-8")
        notes = beat_engine.load_osu_4k_notes(osu_p, diff_key="chaos", role_timeline="k" * 250, role_sr=25)
        assert len(notes) == 8, f"Expected 8 notes, got {len(notes)}"
        # 2-btn hold chord at 1.0s
        c1 = [n for n in notes if n.time == 1.0]
        assert sorted(n.lane for n in c1) == [0, 3] and c1[0].chord_id != -1 and abs(c1[0].duration - 0.8) < 1e-3
        # 2-btn tap chord at 2.0s
        c2 = [n for n in notes if n.time == 2.0]
        assert sorted(n.lane for n in c2) == [1, 2] and c2[0].chord_id != -1 and c2[0].duration == 0.0
        # 3-btn super-chord hold at 3.0s
        c3 = [n for n in notes if n.time == 3.0]
        assert len(c3) == 3 and all(n.sustain_kind == "chord" and abs(n.duration - 1.2) < 1e-3 for n in c3)
        # Non-mania file (Mode: 0) rejected cleanly
        std_p = td_p / "std.osu"
        std_p.write_text("[General]\nMode: 0\n[HitObjects]\n256,192,1000,1,0,0:0:0:0:\n", encoding="utf-8")
        std_notes = beat_engine.load_osu_4k_notes(std_p, diff_key="chaos")
        assert std_notes == []
        # find_osu_4k_chart priority
        found = beat_engine.find_osu_4k_chart(td_p, "test_hash", diff_key="normal")
        assert found == osu_p
        # build_beat_chart automatically loads .osu and returns source='osu' using real cached wav features
        roc_h = "fbbeabc7732d158c1802be5841868469"
        roc_inst = rk.CACHE_DIR / f"{roc_h}_fast_instrumental.wav"
        if roc_inst.exists():
            shutil.copy2(rk.CACHE_DIR / f"{roc_h}_features_{beat_engine.FEAT_CACHE_VER}.npz", td_p / f"test_hash_features_{beat_engine.FEAT_CACHE_VER}.npz")
            ch_osu = beat_engine.build_beat_chart(roc_inst, "test_hash", "chaos", cache_dir=td_p)
            assert ch_osu.source == "osu" and len(ch_osu.notes) == 8 and ch_osu.roll_zones == []
        # Verify runner gracefully returns None when .venv_mapper is absent
        assert isinstance(mapperatorinator_runner.is_mapper_installed(), bool)
        if not mapperatorinator_runner.is_mapper_installed():
            assert mapperatorinator_runner.generate_osu_4k(osu_p, "abc", td_p) is None

        # Test Colab pack export + auto-import watcher + zip-slip rejection + dedupe
        dl_dir = td_p / "downloads"
        dl_dir.mkdir()
        cache2 = td_p / "cache2"
        cache2.mkdir()
        valid_hash = "0123456789abcdef0123456789abcdef"
        import zipfile
        charts_zip = dl_dir / "rap_karaoke_osu_charts.zip"
        with zipfile.ZipFile(charts_zip, "w") as zf:
            zf.writestr(f"{valid_hash}_osu.osu", sample_osu)
            zf.writestr("../../evil.osu", sample_osu)  # must be safely rejected (not hash-named)
            zf.writestr("fedcba9876543210fedcba9876543210_osu.osu", "[General]\nMode: 0\n")  # non-mania ignored
        state_f = cache2 / "osu_imports.json"
        imp1, src1 = mapperatorinator_runner.scan_and_auto_import_downloads(cache2, downloads_dir=dl_dir, state_file=state_f)
        assert imp1 == 1 and src1 == charts_zip.name, f"Expected 1 imported osu from zip, got {(imp1, src1)}"
        assert (cache2 / f"{valid_hash}_osu.osu").exists()
        assert not (td_p / "evil.osu").exists()
        # Second scan skips already-imported zip
        imp2, _ = mapperatorinator_runner.scan_and_auto_import_downloads(cache2, downloads_dir=dl_dir, state_file=state_f)
        assert imp2 == 0, f"Expected dedupe=0 on rescan, got {imp2}"
        # Test export_colab_pack with a real cached MP3 (Rocket) -> preserves original MD5 hash in manifest
        roc_mp3 = Path("/home/sasha/Downloads/rap_karaoke/FFM_Freestyle__Rocket___Фристайл.mp3")
        if roc_mp3.exists():
            pack_zip = td_p / "pack.zip"
            out_p, p_cnt = mapperatorinator_runner.export_colab_pack(
                [{"path": str(roc_mp3), "hash": "fbbeabc7732d158c1802be5841868469", "title": "Rocket"}],
                cache2,
                out_zip=pack_zip,
                diff_key="normal",
            )
            assert p_cnt == 1 and out_p.exists()
            with zipfile.ZipFile(out_p, "r") as zf:
                mf = json.loads(zf.read("manifest.json").decode("utf-8"))
                assert mf["tracks"][0]["hash"] == "fbbeabc7732d158c1802be5841868469"
                assert "fbbeabc7732d158c1802be5841868469.mp3" in zf.namelist()
    print("[PASS] osu!mania 4K parser + Colab 1-zip pack + auto-import watcher (zip-slip/dedupe) OK")


def test_street_brawler():
    from PyQt6.QtGui import QPainter, QPixmap
    import street_brawler

    app = QApplication.instance() or QApplication([])
    b = street_brawler.StreetBrawler()
    assert b.atlas.raw_bg is not None, "Expected bg_street asset loaded"
    assert set(b.atlas.raw_hero) == {"idle", "walk", "jab", "cross", "front_kick", "back_kick", "hurt", "victory"}
    assert set(b.atlas.raw_goblin) == {"idle", "attack", "hurt", "dead"}
    assert set(b.atlas.raw_goblin_green) == {"idle", "attack", "hurt", "dead"}
    assert set(b.atlas.raw_boss) == {"idle", "attack", "hurt", "dead"}
    notes = [beat_engine.BeatNote(id=i, time=2.0 + i * 0.5, lane=i % 4, duration=0.0) for i in range(60)]
    b.build_level(notes, 40.0, "normal")
    assert b.boss is not None and len(b.enemies) >= 7
    assert b.hero_hp == 100.0 and b.ko_count == 0 and not b.boss_defeated

    # 4-ударная комбинация: jab(0) -> cross(1) -> front_kick(2) -> back_kick(3) -> снова 0
    seen_moves = []
    for i in range(5):
        b.on_hit(i % 4, strong=False)
        seen_moves.append(b.hero_move)
    assert seen_moves == [0, 1, 2, 3, 0], f"Expected 4-hit combo cycle, got {seen_moves}"
    assert b.ko_count >= 1, "Expected first goblin KO'd after 5 hits"

    # Промах снижает HP героя, сбрасывает серию и переводит врага в атаку
    hp_before = b.hero_hp
    b.on_miss(heavy=True)
    assert b.hero_hp < hp_before and b.combo_step == 0 and b.hero_state == "hurt"
    target = b._active_target()
    assert target is not None and target.state == "attack"

    # До 82% трека босс недосягаем (нельзя убить за экраном!), а при зачистке улицы приходит подкрепление
    boss_hp_init = b.boss.max_hp
    for _ in range(120):
        b.on_hit(3, strong=True, is_finisher=True, overdrive=True)
        b.update(8.0, 0.02)
    assert b.boss.hp == boss_hp_init and not b.boss_defeated, "Boss must not take damage before 82% of track!"
    assert b._active_target() is not None and b._active_target() is not b.boss, "Reinforcements must keep street active before 82%!"

    # Подход к боссу на последних 18% трека: чистый 1v1 и добивание босса -> victory
    for _ in range(40):
        b.update(35.0, 0.05)
    assert b._active_target() is b.boss, "Expected BIG GOBLIN BOSS target in finale"
    for _ in range(30):
        if b.boss_defeated:
            break
        b.on_hit(3, strong=True, is_finisher=True, overdrive=True)
    assert b.boss_defeated and b.hero_state == "victory"

    # Проверка 2.5D Y-дорожек и анти-слипания (как в Streets of Rage)
    b_gap = street_brawler.StreetBrawler()
    b_gap.build_level(notes, 40.0, "normal")
    for _ in range(40):
        b_gap.update(18.0, 0.05)
    alive_mobs = sorted(
        (e for e in b_gap.enemies if e.kind != "boss" and e.state not in ("dead", "gone")),
        key=lambda e: e.world_x,
    )
    assert len(alive_mobs) >= 4
    assert len({round(e.lane_y, 2) for e in alive_mobs}) >= 3, "Expected enemies spread across multiple Y lanes"
    for i in range(len(alive_mobs)):
        for j in range(i + 1, len(alive_mobs)):
            a, c = alive_mobs[i], alive_mobs[j]
            min_req = 117.9 if abs(a.lane_y - c.lane_y) < 0.35 else 87.9
            assert (c.world_x - a.world_x) >= min_req, f"Goblins too close: {(a.world_x, a.lane_y)} vs {(c.world_x, c.lane_y)}"

    # Быстрый smoke-рендер + проверка reset()
    pm = QPixmap(520, 210)
    p = QPainter(pm)
    b.paint(p, 0, 0, 520, 210, 0.3, 0.0, 1.0, overdrive=True, is_holding=False)
    p.end()

    b.reset()
    assert b.ko_count == 0 and not b.boss_defeated and b.hero_world_x == 0.0 and b.hero_hp == 100.0
    print("[PASS] StreetBrawler (level/4-hit combo/KO/miss/boss finale/paint/reset) OK")


def test_towers_and_tekken_arena():
    from PyQt6.QtGui import QPainter, QPixmap
    import tekken_arena

    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mgr = tekken_arena.TowerManager(
            config_path=td_p / "towers.json",
            progress_path=td_p / "tower_progress.json",
        )
        assert (td_p / "towers.json").exists() and len(mgr.towers) == 3
        assert mgr.is_floor_unlocked("tower_1", 1)
        assert not mgr.is_floor_unlocked("tower_1", 2)
        assert mgr.is_floor_unlocked("tower_1", 2, free_play=True)
        mgr.mark_floor_cleared("tower_1", 1, 9500)
        assert mgr.is_floor_unlocked("tower_1", 2)
        mgr.set_floor_track("tower_1", 1, "/tmp/demo.mp3", query="demo")
        mgr.set_floor_difficulty("tower_1", 1, "hard")
        mgr.load()
        assert mgr.get_tower("tower_1")["floors"][0]["difficulty"] == "hard"
        mgr.reset_tower_progress("tower_1")
        assert not mgr.is_floor_unlocked("tower_1", 2)

        # Проверяем TekkenArena с реальным shish.png + фолбэком boss.png и честным HP-бюджетом
        ctx = {
            "tower_id": "tower_1",
            "tower_name": "БАШНЯ 1",
            "arena_bg": "arena_tower_1",
            "accent_color": "#ff477e",
            "floor": 4,
            "total_floors": 4,
            "enemy_name": "BOSS: БАШНЯ 1",
            "enemy_sprite": "boss_tower_1",
            "difficulty": "hard",
            "density": 1.0,
            "is_boss": True,
            "hardcore_ko": True,
        }
        arena = tekken_arena.TekkenArena(ctx)
        assert len(arena._raw_hero) == 8, f"Expected 8 hero sprites from shish.png, got {list(arena._raw_hero)}"
        assert set(arena._raw_enemy) == {"idle", "attack", "hurt", "dead"}
        notes = [beat_engine.BeatNote(id=i, time=2.0 + i * 0.5, lane=i % 4, duration=(0.5 if i % 6 == 0 else 0.0)) for i in range(80)]
        arena.build_level(notes, 45.0, "hard")
        assert arena.enemy_max_hp >= 100.0, f"Expected calibrated boss HP >= 100, got {arena.enemy_max_hp}"

        # Tag assist от микрофона лечит и подсвечивает
        arena.on_miss(heavy=True)
        hp_after_miss = arena.hero_hp
        arena.update(3.0, 0.5, p1_rapping=True)
        assert arena.hero_hp > hp_after_miss and arena._tag_assist_glow > 0.25

        # Добивание босса -> K.O. / boss_defeated / victory
        for _ in range(120):
            if arena.is_victory:
                break
            arena.on_hit(3, strong=True, is_finisher=True, overdrive=True)
        assert arena.is_victory and arena.boss_defeated and arena.hero_state == "victory"

        pm = QPixmap(520, 210)
        p = QPainter(pm)
        arena.paint(p, 0, 0, 520, 210, 0.25, 0.0, 2.0, overdrive=True, is_holding=False)
        p.end()

        arena.reset()
        assert not arena.is_victory and arena.enemy_hp == arena.enemy_max_hp and arena.hero_hp == arena.hero_max_hp

        panel = tekken_arena.TowersPanel(mgr)
        panel.resize(1080, 680)
        assert panel.tower_lst.count() == 3
    print("[PASS] TowerManager + TekkenArena (sprites/HP budget/tag assist/KO/hardcore/TowersPanel) OK")


if __name__ == "__main__":
    test_rza_sounds_and_mangle()
    test_role_classification()
    test_vocal_scorer_and_lyrics_fixes()
    test_beat_chart_and_difficulties()
    test_intro_buzz_beat_alignment()
    test_osu_4k_parser_and_mapper_hook()
    test_fast_dsp_stems_and_tiering()
    test_haute42_hardware()
    test_street_brawler()
    test_towers_and_tekken_arena()
    test_ui_stage_and_leaderboard()
    print("ALL TESTS PASSED!")
