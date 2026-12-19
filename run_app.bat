@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [SP-ABSA] Virtual environment not found at .venv\Scripts\python.exe
    echo [SP-ABSA] Create it and install dependencies first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    exit /b 1
)

echo [SP-ABSA] Starting Streamlit dashboard at http://localhost:8501 ...
echo [SP-ABSA] Equivalent command: streamlit run app/app.py
".venv\Scripts\python.exe" -X utf8 -m streamlit run app\app.py
endlocal
