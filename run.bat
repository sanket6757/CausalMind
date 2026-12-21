@echo off
cd /d "%~dp0"
pip install -r backend\requirements.txt
python run.py
pause
