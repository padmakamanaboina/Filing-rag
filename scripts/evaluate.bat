@echo off
cd /d "%~dp0.."
python -m filings_rag.evaluate --chunk page 300
pause
