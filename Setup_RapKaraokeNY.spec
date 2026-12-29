# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec: собирает единый Windows-установщик Setup_RapKaraokeNY.exe
# с вшитым payload.zip (код + assets + rza_samples + 9 .osu + опционально UVR).

from pathlib import Path

datas = []
payload = Path("payload.zip")
if payload.exists():
    datas.append((str(payload), "."))

a = Analysis(
    ["installer_gui.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "numpy", "scipy", "PyQt6", "matplotlib"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Setup_RapKaraokeNY",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    icon="rap-karaoke-ny.png" if Path("rap-karaoke-ny.png").exists() else None,
)
