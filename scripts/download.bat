@echo off
cd /d "%~dp0.."
python -m filings_rag.download --max-docs 10
pause
