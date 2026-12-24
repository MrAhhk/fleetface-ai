@echo off
chcp 65001 >nul
cd /d "%~dp0"
"..\demo\.venv\Scripts\python.exe" server.py
pause
