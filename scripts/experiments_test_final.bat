@echo off
cd /d "%~dp0.."
python -m filings_rag.experiments --split test
pause
