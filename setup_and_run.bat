@echo off
echo ============================================================
echo   Stock Intelligence Advisor - Setup
echo ============================================================

REM Navigate to the project folder
cd /d "%~dp0"

REM Check if .env exists
if not exist ".env" (
    echo.
    echo [!] Creating .env from example...
    copy ".env.example" ".env"
    echo [!] IMPORTANT: Edit .env and add your GEMINI_API_KEY!
    echo     Get a free key at: https://aistudio.google.com/app/apikey
    echo.
    pause
)

REM Install dependencies
echo Installing Python dependencies...
pip install -r requirements.txt --quiet

echo.
echo ============================================================
echo Setup complete!
echo.
echo  To run the DASHBOARD (browser UI):
echo    streamlit run app.py
echo.
echo  To run the CLI MONITOR (terminal):
echo    python run_monitor.py
echo.
echo  FIRST: Make sure your GEMINI_API_KEY is in .env
echo ============================================================
pause
