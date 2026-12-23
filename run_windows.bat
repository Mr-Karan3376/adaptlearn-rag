@echo off
cd /d "%~dp0"

if not exist ".venv" (
    echo Creating Python virtual environment...
    py -m venv .venv 2>nul || python -m venv .venv
)

call .venv\Scripts\activate.bat
echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Starting AdaptLearn RAG at http://127.0.0.1:5000 ...
start "" http://127.0.0.1:5000
python -m backend.app
pause