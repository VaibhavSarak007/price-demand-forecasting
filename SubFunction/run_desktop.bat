@echo off
REM Starts the Desktop app (Demo.py)
cd /d "%~dp0"
if not exist venv\Scripts\python.exe goto notsetup
call venv\Scripts\activate.bat
python -c "import customtkinter" >nul 2>nul
if errorlevel 1 goto notsetup

echo Starting desktop app... (close the app window to exit)
python Demo.py
if errorlevel 1 pause
exit /b 0

:notsetup
echo [ERROR] The Desktop app (Demo.py) is not set up yet. Double-click setup_desktop.bat first.
pause
exit /b 1
