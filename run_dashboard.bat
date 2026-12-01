@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo ChurnGuard - Python 3.15 launcher
echo ============================================================

REM Require Python 3.15 explicitly, so another installed version is not used.
py -3.15 --version
if errorlevel 1 (
    echo ERROR: Python 3.15 was not found by the Windows Python Launcher.
    echo Install Python 3.15 64-bit and ensure the Python Launcher is installed.
    pause
    exit /b 1
)

REM Rebuild the environment if it was created with another Python version.
if exist .venv (
    .venv\Scripts\python.exe --version 2>nul | findstr /C:"Python 3.15" >nul
    if errorlevel 1 (
        echo Removing old virtual environment created with another Python version...
        rmdir /s /q .venv
    )
)

if not exist .venv (
    echo Creating virtual environment with Python 3.15...
    py -3.15 -m venv .venv
    if errorlevel 1 (
        echo ERROR: Could not create the Python 3.15 environment.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Could not activate virtual environment.
    pause
    exit /b 1
)

python --version
python -m pip install --upgrade pip
if errorlevel 1 goto install_error

echo Installing dependencies compatible with Python 3.15...
python -m pip install -r requirements.txt
if errorlevel 1 goto install_error

echo Training ChurnGuard model...
python train_model.py
if errorlevel 1 goto train_error

echo Starting Streamlit dashboard...
python -m streamlit run dashboard\app.py
if errorlevel 1 goto dashboard_error

goto end

:install_error
echo.
echo ERROR: Dependency installation failed.
echo Check your internet connection and scroll up for the pip error.
pause
exit /b 1

:train_error
echo.
echo ERROR: Model training failed. Review the error above.
pause
exit /b 1

:dashboard_error
echo.
echo ERROR: Streamlit failed to start.
pause
exit /b 1

:end
pause
endlocal
