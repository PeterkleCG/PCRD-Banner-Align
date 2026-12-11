@echo off
cd /d "%~dp0"
pip install PySide6 opencv-python numpy pyinstaller
pyinstaller --noconsole --onefile banner_align_app.py --name BannerAligner --hidden-import banner_align
pause
