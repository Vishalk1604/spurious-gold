@echo off
REM ============================================================================
REM  Lumina FIELD mode -- serve the phone capture app over the local network so a
REM  phone on the SAME Wi-Fi / hotspot can reach it. Binds all interfaces (0.0.0.0).
REM  On the phone's browser, open:  http://<THIS-PC-IP>:8080/app
REM  (the LAN IP is printed below).  :8000 is never touched (Unreal's MCP server).
REM ============================================================================
setlocal enableextensions
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
set "PORT=8080"
cd /d "%ROOT%"

if not exist "%PY%" ( echo [ERROR] venv python not found at "%PY%". & pause & exit /b 1 )

echo Freeing port %PORT% ...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":%PORT%" ^| findstr LISTENING') do taskkill /F /PID %%p >nul 2>&1

REM --- HTTPS is required for the phone's live-camera auto-capture (getUserMedia
REM     is blocked on plain http://<ip>). Make a self-signed cert if missing. -----
if not exist "%ROOT%certs\dev.crt" (
  echo Generating self-signed HTTPS certificate ...
  "%PY%" "%ROOT%scripts\gen_cert.py"
  if errorlevel 1 (
    echo [ERROR] cert generation failed. Install the dependency, then re-run:
    echo         "%PY%" -m pip install cryptography
    pause
    exit /b 1
  )
)

echo.
echo === Open this on your PHONE (same Wi-Fi / hotspot) ===
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4"') do (
  for /f "tokens=* delims= " %%b in ("%%a") do echo    https://%%b:%PORT%/app
)
echo    (if several are listed, use the one on your hotspot / Wi-Fi adapter)
echo    First visit shows a "not secure" warning -- tap Advanced -^> Proceed (self-signed).
echo ======================================================
echo.
echo Starting Lumina field server (HTTPS) on 0.0.0.0:%PORT% ...  (Ctrl+C to stop)
"%PY%" -m uvicorn web.app:app --host 0.0.0.0 --port %PORT% ^
  --ssl-keyfile "%ROOT%certs\dev.key" --ssl-certfile "%ROOT%certs\dev.crt"
endlocal
