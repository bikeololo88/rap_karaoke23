@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [*] Сборка Setup_RapKaraokeNY.exe (PyInstaller)...
python -m pip install --upgrade pip pyinstaller pillow
python -c "import zipfile, pathlib, json; base=pathlib.Path('.'); files=['beat_engine.py','haute42_driver.py','mapperatorinator_runner.py','midi_mapper.py','newyear_stage.py','rap_karaoke.py','rap_karaoke_app.py','rza_sounds.py','street_brawler.py','tekken_arena.py','vocal_scorer.py','requirements.txt','run_windows.bat','run_windows_fast.bat','install_windows.bat','install_mapper_windows.bat','README_FRIENDS.md','Roboto-Bold.ttf','rap-karaoke-ny.png','rap-karaoke-ny.svg','generate_osu_colab.ipynb','towers.json']; z=zipfile.ZipFile('payload.zip','w',zipfile.ZIP_DEFLATED); [z.write(f,'rap_karaoke_ny/'+f) for f in files if pathlib.Path(f).exists()]; [z.write(p,'rap_karaoke_ny/'+p.as_posix()) for d in ('assets','rza_samples','bundled_osu','bundled_models') if pathlib.Path(d).exists() for p in pathlib.Path(d).rglob('*') if p.is_file()]; z.close(); print('payload.zip OK')"
pyinstaller --noconfirm --clean Setup_RapKaraokeNY.spec
echo.
echo [OK] Готово: dist\Setup_RapKaraokeNY.exe
pause
