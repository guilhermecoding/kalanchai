@echo off
cd /d "%~dp0"
echo Starting Kalanchoe AI - Experimental Visual Classification Prototype...
".venv\Scripts\python.exe" scripts\kalanchoe_app.py --host 127.0.0.1 --port 8000 --open-browser
pause
