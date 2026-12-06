@echo off
REM PrepTalk launcher for Windows (Command Prompt).
REM   run.bat          set up if needed, then start the app at http://localhost:8501
REM   run.bat setup    create the virtual environment and install dependencies only
REM   run.bat data     download all datasets (Kaggle + Hugging Face) and prepare them
REM   run.bat train    train + evaluate all six ML models
REM   run.bat evidence run representative inputs through the whole pipeline
REM   run.bat test     run the unit tests
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo ==^> Creating virtual environment
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error
if not exist .venv\.installed (
  echo ==^> Installing dependencies - first run downloads about 3 GB
  python -m pip install --quiet --upgrade pip
  python -m pip install -r requirements.txt || goto :error
  echo done> .venv\.installed
)
if not exist .env copy .env.example .env >nul

set CMD=%1
if "%CMD%"=="" set CMD=app
if "%CMD%"=="setup" echo Setup complete. & goto :eof
if "%CMD%"=="app"   streamlit run app.py & goto :eof
if "%CMD%"=="data"  python scripts\download_data.py & python scripts\prepare_data.py & goto :eof
if "%CMD%"=="train" python scripts\train_cv_classifier.py & python scripts\train_difficulty.py & python scripts\prepare_data.py & python scripts\train_job_seniority.py & python scripts\train_answer_scorer.py & python scripts\train_answer_type.py & python scripts\evaluate_wrong_answers.py & python scripts\train_delivery.py & python scripts\make_diagrams.py & goto :eof
if "%CMD%"=="evidence" python scripts\run_representative_tests.py & goto :eof
if "%CMD%"=="test"  python -m pytest -q & goto :eof
echo Unknown command "%CMD%". Use: app ^| setup ^| data ^| train ^| evidence ^| test
exit /b 2

:error
echo Setup failed. Check that Python 3.10+ is installed and on PATH.
exit /b 1
