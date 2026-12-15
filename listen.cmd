@echo off
rem Listen test: Nexa only shows and saves what speech recognition heard (logs\listen). Ctrl+C to stop.
"%~dp0VoiceAI-Agent\.venv\Scripts\voiceai.exe" listen %*
if errorlevel 1 pause
