@echo off
REM Starts the Streamlit web app (app.py)
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto notsetup
call venv\Scripts\activate.bat
python -c "import streamlit" >nul 2>nul
if errorlevel 1 goto notsetup

echo Starting web app... it will open at http://localhost:8501
echo Press Ctrl+C in this window to stop.
REM open the browser after a few seconds (server needs time to start)
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
streamlit run app.py --server.headless true --server.port 8501
pause
exit /b 0

:notsetup
echo [ERROR] The Streamlit web app (app.py) is not set up yet. Double-click setup_streamlit.bat first.
pause
exit /b 1
