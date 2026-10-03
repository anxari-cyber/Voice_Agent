@echo off
rem Live barge-in test: talk to Nexa, press Ctrl+C when done; a report is written to logs\live.
cd /d "%~dp0VoiceAI-Agent"
".venv\Scripts\python.exe" -m bench.live_bargein %*
pause
