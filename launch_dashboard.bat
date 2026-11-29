@echo off
cd /d "%~dp0"
echo Starting Stock Intelligence Advisor Dashboard...
echo Open your browser at: http://localhost:8501
echo Press Ctrl+C to stop.
echo.
streamlit run app.py --server.port 8501 --server.address localhost --server.headless true
