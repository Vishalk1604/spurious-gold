@echo off
REM ============================================================================
REM  Lumina (Gold Authentication System) one-click demo launcher.
REM  Boots the FastAPI site (v2 model auto-loaded) on :8080 and opens the browser.
REM  Runs the segmentation + carve + correction + density pipeline in-process.
REM
REM  Double-click this file, or run it from Visual Studio, to start the demo.
REM ============================================================================
setlocal enableextensions
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
set "PORT=8080"
cd /d "%ROOT%"

if not exist "%PY%" (
  echo [ERROR] venv python not found at "%PY%".
  echo         Create it and install deps first ^(see README^).
  pause
  exit /b 1
)

REM --- free port 8080 only (NEVER touch :8000 = Unreal Editor's MCP server) ----
echo Checking for a leftover server on :%PORT% ...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":%PORT%" ^| findstr LISTENING') do (
  echo   killing stale PID %%p on :%PORT%
  taskkill /F /PID %%p >nul 2>&1
)

REM --- launch the site in its own window ---------------------------------------
echo Starting Lumina site on http://127.0.0.1:%PORT% ...
start "Lumina site" "%PY%" -m uvicorn web.app:app --host 127.0.0.1 --port %PORT% --app-dir "%ROOT%."

REM --- wait for the model to load, then open the browser -----------------------
echo Waiting for the model to load ...
set /a _tries=0
:waitloop
set /a _tries+=1
timeout /t 2 /nobreak >nul
powershell -NoProfile -Command "try{(Invoke-WebRequest -UseBasicParsing http://127.0.0.1:%PORT%/health -TimeoutSec 2)^|Out-Null;exit 0}catch{exit 1}" >nul 2>&1
if errorlevel 1 (
  if %_tries% GEQ 20 (
    echo [WARN] server did not answer /health after ~40s; opening anyway.
    goto :openit
  )
  goto :waitloop
)

:openit
start "" http://127.0.0.1:%PORT%
echo.
echo Lumina demo is running at http://127.0.0.1:%PORT%
echo Close the "Lumina site" window to stop the server.
endlocal
