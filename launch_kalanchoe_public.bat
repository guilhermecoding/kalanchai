@echo off
cd /d "%~dp0"
echo Starting Kalanchoe AI local server + public HTTPS link...
start "Kalanchoe AI Server" /min ".venv\Scripts\python.exe" scripts\kalanchoe_app.py --host 127.0.0.1 --port 8000
timeout /t 3 /nobreak >nul
echo.
echo Trying Cloudflare Quick Tunnel first (fallback: localhost.run via SSH)...
echo Keep this window open while colleagues are using the link.
echo.
".venv\Scripts\cloudflared.exe" tunnel --url http://127.0.0.1:8000 --no-autoupdate
if errorlevel 1 (
    echo.
    echo Cloudflare rate-limited. Switching to free localhost.run HTTPS tunnel...
    ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
)
pause
