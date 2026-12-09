@echo off
REM Purpose: Windows launcher - starts the Whisper server in its own window (if it is not
REM          running yet), waits until it answers /health, then opens the Gradio web UI.
REM Input:   none. Uses .venv\Scripts\python.exe if present, otherwise "python" on PATH
REM          (run it from an activated environment that has both requirement sets installed).
REM Output:  "Whisper server" window on port 8000 and the web UI at http://127.0.0.1:7860
REM Author:  Team (integration)
cd /d "%~dp0"

set PYTHON=python
if exist .venv\Scripts\python.exe set PYTHON=.venv\Scripts\python.exe

REM ---- start the server only if nothing answers on port 8000 ----
curl -s http://127.0.0.1:8000/health >nul 2>&1
if errorlevel 1 (
    echo Starting Whisper server in a new window...
    start "Whisper server" %PYTHON% server\transcribe_server.py
)

REM ---- wait for the model to load ----
echo Waiting for the Whisper server (first start loads the model, ~10-30 s)...
:wait_server
ping -n 3 127.0.0.1 >nul
curl -s http://127.0.0.1:8000/health >nul 2>&1
if errorlevel 1 goto wait_server

REM ---- open the web UI ----
echo Server ready. Opening the web UI...
%PYTHON% client\app.py --ui
