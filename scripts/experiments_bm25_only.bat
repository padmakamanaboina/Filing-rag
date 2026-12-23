@echo off
cd /d "%~dp0.."
python -m filings_rag.experiments --skip-dense
pause
