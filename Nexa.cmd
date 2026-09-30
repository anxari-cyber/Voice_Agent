@echo off
rem Start the Nexa desktop app (no console window). Double-click this file, or run  .\Nexa
set "NEXA=%~dp0VoiceAI-Agent\.venv\Scripts\nexa.exe"
if not exist "%NEXA%" (
  echo Nexa is not installed yet. In the VoiceAI-Agent folder run:  python -m pip install -e .
  pause
  exit /b 1
)
start "" "%NEXA%"
