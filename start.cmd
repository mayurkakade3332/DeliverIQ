@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv
if errorlevel 1 goto fail
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
if not exist models.joblib python train.py
if errorlevel 1 goto fail
if not exist promise.joblib python promise.py
if errorlevel 1 goto fail
python -m streamlit run app.py --server.address localhost
exit /b
:fail
echo Setup failed. Read the error above.
pause
