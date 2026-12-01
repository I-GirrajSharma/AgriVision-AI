@echo off
REM ===================================================================
REM  AgriVision AI - one-click launcher (Windows)
REM  Double-click this file. The app opens in your browser at
REM  http://localhost:8501   Close this window to stop the app.
REM  Works fully offline.
REM ===================================================================
cd /d "%~dp0"
title AgriVision AI

if not exist "venv\Scripts\python.exe" (
    echo.
    echo  [ERROR] The virtual environment "venv" was not found in:
    echo          %cd%
    echo.
    echo  Create it once, with internet, by running these commands here:
    echo     py -3.12 -m venv venv
    echo     venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "model\trained_model.keras" (
    echo.
    echo  [WARNING] model\trained_model.keras is missing.
    echo  The app will open, but Disease Detection needs a trained model.
    echo.
)

echo.
echo  Starting AgriVision AI ... the browser opens automatically.
echo  Keep this window open while you use the app.
echo.
"venv\Scripts\python.exe" -m streamlit run app.py
pause
