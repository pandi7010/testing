@echo off
REM 21 Grade Cashew - Conveyor Timing Tester
cd /d "%~dp0"
python -c "import cv2, numpy, PIL" 2>nul
if errorlevel 1 (
    echo Installing required packages...
    python -m pip install -r requirements.txt
)
python main.py
if errorlevel 1 pause
