@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo   DEMO NHAN DIEN KHUON MAT MOBILEFACENET + CSRT TRACKER
echo   Mo giao dien Android Box + App Chu phuong tien tai:
echo   http://127.0.0.1:5000
echo ============================================================
".venv\Scripts\python.exe" app.py
pause
