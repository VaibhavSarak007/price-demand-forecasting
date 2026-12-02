@echo off
REM ============================================================
REM  One-time setup for the Streamlit web app
REM  Creates the Python environment (venv), installs packages,
REM  prepares the dataset and trains the models.
REM ============================================================
cd /d "%~dp0"

echo.
echo === [1/4] Creating virtual environment "venv" ===
if exist venv\Scripts\python.exe (
    echo venv already exists - reusing it
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.10 -m venv venv 2>nul || py -3 -m venv venv
    ) else (
        python -m venv venv
    )
)
if not exist venv\Scripts\python.exe (
    echo [ERROR] Python not found. Install Python 3.10 or newer from https://www.python.org/downloads/windows/
    echo         and tick "Add python.exe to PATH" during install.
    pause
    exit /b 1
)
call venv\Scripts\activate.bat
python --version

echo.
echo === [2/4] Installing packages (requirements_streamlit.txt) ===
python -m pip install --upgrade pip
pip install -r requirements_streamlit.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo === [3/4] Preparing dataset ===
python generate_dummy_data.py

echo.
echo === [4/4] Training models ===
python train.py --if-needed
if errorlevel 1 (
    echo [ERROR] Training failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Streamlit web app setup complete! Now double-click run_streamlit.bat
echo ============================================================
pause
